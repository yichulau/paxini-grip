# ==================== CELL 1 ====================
#@title 1. Configuration, GPU Check & Google Drive Mount
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---- Configurable Parameters ----
REPO_URL = "https://github.com/yichulau/paxini-grip.git"
REPO_REF = "master"  # or pin a commit SHA / PR branch
HF_DATASET_ID = "YiChuLau/paxini-paper-bag-tactile-91hz"
HF_REVISION = "f5e872b406ffda029930e7fd7c828658adadd386"  # set to "main" to pull newer Indonesian waves
RUN_CANDIDATES = ["G5", "G6-D", "G6-A", "G6-B", "G6-C", "G6-E"]
EPOCHS = int(os.environ.get("PAXINI_EPOCHS", "140"))
SWA_START = int(os.environ.get("PAXINI_SWA_START", "105"))
EARLY_STOP_PATIENCE = int(os.environ.get("PAXINI_EARLY_STOP_PATIENCE", "25"))
SEED = int(os.environ.get("PAXINI_SEED", "42"))
FORCE_RERUN = os.environ.get("PAXINI_FORCE_RERUN", "0") == "1"
SMOKE_TEST_MAX_ZIPS = int(os.environ["PAXINI_SMOKE_MAX_ZIPS"]) if os.environ.get("PAXINI_SMOKE_MAX_ZIPS") else None
DRIVE_ROOT_OVERRIDE = os.environ.get("PAXINI_DRIVE_ROOT")
REPO_DIR_OVERRIDE = os.environ.get("PAXINI_REPO_DIR")
HF_SNAPSHOT_OVERRIDE = os.environ.get("PAXINI_HF_SNAPSHOT_DIR")

_LOCAL_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_LOCAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_LOCAL_REPO_ROOT))

from paxini_grip.blind_classifier import extract_episode_tensors
from paxini_grip.episode_qc import compute_active_contact_tactile_sha256, compute_raw_tactile_sha256
from paxini_grip.specimen_eval import extract_episode_utc_raw
from paxini_grip.tacnet_v2 import (
    DEFAULT_BAKERY_DISPLAY_NAMES,
    DEFAULT_BAKERY_JOINT_CLASSES,
    DEFAULT_BAKERY_QA_STATUS,
    DEFAULT_BAKERY_SPOKEN_TEMPLATES,
    TACNET_V2_ARCH,
    TACNET_V2_SCHEMA,
    TacNetV2,
    build_torch_tacnet_v2,
    export_torch_tacnet_v2_weights,
    extract_spatial_from_taxels,
)
from paxini_grip.task_training import load_task_samples_from_dataset_dirs
from paxini_grip.training_protection import TrainingProtectionError, TrainingProtectionPolicy

CLASSES = list(DEFAULT_BAKERY_JOINT_CLASSES)

_GEN6_CACHE_REQUIRED_KEYS: Tuple[str, ...] = (
    "Xp_4f", "Xs_4f", "Xsp_4f",
    "Xp_2f_top", "Xs_2f_top", "Xsp_2f_top",
    "Xp_2f_im", "Xs_2f_im", "Xsp_2f_im",
    "Xp_2f_alt", "Xs_2f_alt", "Xsp_2f_alt",
    "y", "n_fingers_raw",
    "specimen_ids", "device_ids", "session_ids",
)


def load_or_build_gen6_feature_cache(
    *,
    drive_root: Path | str,
    hf_revision: str = HF_REVISION,
    hf_dataset_id: str = HF_DATASET_ID,
    hf_snapshot_override: Optional[Path | str] = None,
    smoke_test_max_zips: Optional[int] = None,
    force_rerun: bool = False,
    ws_b_split_path: Optional[Path | str] = None,
    prospective_rule_path: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str, TrainingProtectionPolicy]:
    """Load a verified Gen-6 Drive feature cache or build one through the protected raw `.npz` loader.

    Always loads & verifies :class:`TrainingProtectionPolicy` FIRST (even on cache hits).
    Refuses unsafe, tampered, or old/unproven caches fail-closed (never silently uses them).
    """
    # 1. ALWAYS load & verify protection policy FIRST (missing/corrupt/tampered -> ProtectionConfigError)
    policy = TrainingProtectionPolicy.load(
        ws_b_split_path=ws_b_split_path,
        prospective_rule_path=prospective_rule_path,
    )

    drive_p = Path(drive_root)
    if hf_snapshot_override is not None:
        resolved_hf_rev = str(hf_revision)
        rev_short = resolved_hf_rev[:8] + ("_smoke" if smoke_test_max_zips else "")
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        ds_info = api.dataset_info(repo_id=hf_dataset_id, revision=hf_revision)
        resolved_hf_rev = str(ds_info.sha)
        rev_short = resolved_hf_rev[:8] + ("_smoke" if smoke_test_max_zips else "")
    print(f"Resolved HF dataset {hf_dataset_id} @ {resolved_hf_rev}")

    hf_local_dir = drive_p / "hf_cache" / rev_short
    feat_cache_npz = drive_p / "feature_cache" / f"features_{rev_short}_v1.npz"
    manifest_json = drive_p / "manifests" / f"manifest_{rev_short}_v1.json"

    # 2. Verified cached-feature shortcut (never bypasses policy; old/unproven/unsafe caches abort)
    if (feat_cache_npz.exists() or manifest_json.exists()) and not force_rerun:
        if not (feat_cache_npz.exists() and manifest_json.exists()):
            raise TrainingProtectionError(
                f"run_colab_gen6_pipeline ABORT: incomplete feature cache ({feat_cache_npz} / {manifest_json}) "
                f"cannot prove its contents are safe. Delete the stale cache or rerun with PAXINI_FORCE_RERUN=1."
            )
        print(f"Loading and verifying cached features from {feat_cache_npz} ...")
        try:
            with np.load(feat_cache_npz, allow_pickle=True) as cache:
                cache_data = {k: cache[k] for k in cache.files}
            manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TrainingProtectionError(
                f"run_colab_gen6_pipeline ABORT: corrupt feature cache or manifest at {feat_cache_npz}: {exc}"
            ) from exc
        policy.verify_feature_cache(
            cache_data,
            manifest,
            context="run_colab_gen6_pipeline.cache",
            required_array_keys=_GEN6_CACHE_REQUIRED_KEYS,
            allow_eval_episodes=False,
        )
        print(
            f"Verified and loaded {len(cache_data['y'])} episodes "
            f"({len(set(cache_data['specimen_ids'].tolist()))} unique specimen IDs) from cache."
        )
        return cache_data, manifest, resolved_hf_rev, rev_short, policy

    # 3. Build cache from raw shift zips/dirs through the verified loader
    t0 = time.time()
    if hf_snapshot_override is not None:
        snap = Path(hf_snapshot_override)
    else:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                repo_id=hf_dataset_id,
                repo_type="dataset",
                revision=resolved_hf_rev,
                local_dir=str(hf_local_dir),
                allow_patterns=["shifts/*.zip", "shifts/*/*.zip"],
            )
        )
    shift_zips = sorted(snap.glob("shifts/**/*.zip"))
    if smoke_test_max_zips is not None:
        shift_zips = shift_zips[:smoke_test_max_zips]
        print(f"[SMOKE TEST] Limiting to {len(shift_zips)} shift zips.")
    print(f"Synced {len(shift_zips)} shift zips in {time.time() - t0:.1f}s")

    with tempfile.TemporaryDirectory(prefix="paxini_unpack_") as td:
        unpacked = Path(td)
        ds_dirs: List[Path] = []
        if shift_zips:
            for zp in shift_zips:
                out_d = unpacked / zp.parent.name / zp.stem
                out_d.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(out_d)
                for mp in sorted(out_d.rglob("manifest.json")):
                    ds_dirs.append(mp.parent)
        elif snap.exists():
            ds_dirs = sorted(mp.parent for mp in snap.rglob("manifest.json"))

        if not ds_dirs:
            raise FileNotFoundError(f"No shift zips or unpacked manifests found under {snap}")

        samples, _load_report = load_task_samples_from_dataset_dirs(
            ds_dirs,
            allow_non_physical_provenance=False,
            protection_policy=policy,
            protection_mode="filter",
        )
        policy.assert_training_allowed(
            samples,
            record_getter=lambda s: s.record,
            context="run_colab_gen6_pipeline.loaded_samples",
            require_non_empty=True,
        )
        print(f"Loaded {len(samples)} allowed historical training samples from {len(ds_dirs)} manifests.")

        Xp_4f_l, Xs_4f_l, Xsp_4f_l = [], [], []
        Xp_top_l, Xs_top_l, Xsp_top_l = [], [], []
        Xp_im_l, Xs_im_l, Xsp_im_l = [], [], []
        Xp_alt_l, Xs_alt_l, Xsp_alt_l = [], [], []
        y_l, nf_l, spec_l, dev_l, sess_l, sha_l = [], [], [], [], [], []
        verified_records: List[Dict[str, Any]] = []

        for s in samples:
            r = s.record
            em = r.get("training_eligibility_by_task") or {}
            if not (em.get("product_identity", {}).get("eligible") and em.get("freshness", {}).get("eligible")):
                continue
            key = f"{r.get('product_identity')}|{r.get('freshness')}"
            sha = str(r.get("raw_tactile_sha256") or "").strip().lower()
            if key not in CLASSES or not sha:
                continue
            vp = r.get("_verified_npz_path")
            if not vp or not Path(str(vp)).exists():
                raise TrainingProtectionError(
                    f"run_colab_gen6_pipeline ABORT: sample sha={sha[:12]} missing _verified_npz_path "
                    f"(refusing unverified manifest.json SHA lookup)."
                )
            npz_p = Path(str(vp))
            with np.load(npz_p) as d:
                ts = np.array(d["timestamps_s"])
                tax = np.array(d["tactile_taxels"])
                wr = np.array(d["resultant_wrench"])
                met = np.array(d["contact_metrics"]) if "contact_metrics" in d.files else None
            if tax.ndim != 4 or tax.shape[1] < 2:
                continue

            computed_raw_sha = compute_raw_tactile_sha256(tax, wr)
            rec_verify = dict(r)
            if sha and computed_raw_sha != sha:
                rec_verify["claimed_raw_tactile_sha256"] = sha
                rec_verify["_raw_sha_mismatch"] = True
            rec_verify["raw_tactile_sha256"] = computed_raw_sha
            act_sha = compute_active_contact_tactile_sha256(tax, wr)
            if act_sha:
                rec_verify["active_contact_tactile_sha256"] = act_sha
            policy.assert_training_allowed([rec_verify], context=f"run_colab_gen6_pipeline.npz:{npz_p.name}")
            verified_records.append(rec_verify)

            n_f = int(tax.shape[1])
            sp4, ex4 = extract_spatial_from_taxels(tax, wr)
            Xp_4f_l.append(np.concatenate([np.asarray(s.tensors.x_phys, dtype=np.float32), ex4], axis=0))
            Xs_4f_l.append(np.asarray(s.tensors.x_seq, dtype=np.float32))
            Xsp_4f_l.append(sp4)

            # Strongest-2F view (Gen 5 style)
            f_peaks = np.maximum(tax[:, :, :, 2], 0.0).sum(axis=2).max(axis=0)
            top2 = sorted(np.argsort(f_peaks)[-2:].tolist())
            ep_top = extract_episode_tensors(ts, tax[:, top2], wr[:, top2], met[:, top2] if met is not None and met.ndim == 3 else None)
            Xp_top_l.append(np.concatenate([ep_top.x_phys, ep_top.x_extra_phys], axis=0))
            Xs_top_l.append(ep_top.x_seq)
            Xsp_top_l.append(ep_top.x_spatial)

            # Fixed physical Index-Tip + Middle-Tip pair (strictly by name via s.tensors.finger_names)
            im_idx = [0, 1]
            f_names = [str(x).lower() for x in (getattr(s.tensors, "finger_names", None) or r.get("finger_names") or [])]
            if len(f_names) == n_f:
                idx_m = [i for i, fn in enumerate(f_names) if "index" in fn]
                mid_m = [i for i, fn in enumerate(f_names) if "middle" in fn]
                if idx_m and mid_m:
                    im_idx = [idx_m[0], mid_m[0]]
            ep_im = extract_episode_tensors(ts, tax[:, im_idx], wr[:, im_idx], met[:, im_idx] if met is not None and met.ndim == 3 else None)
            Xp_im_l.append(np.concatenate([ep_im.x_phys, ep_im.x_extra_phys], axis=0))
            Xs_im_l.append(ep_im.x_seq)
            Xsp_im_l.append(ep_im.x_spatial)

            # Secondary 2F view
            if n_f >= 3:
                order = np.argsort(f_peaks)
                alt2 = sorted([int(order[-1]), int(order[-3])]) if f_peaks[order[-3]] > 0.1 * f_peaks[order[-1]] else [0, 1]
            else:
                alt2 = [0, 1]
            ep_alt = extract_episode_tensors(ts, tax[:, alt2], wr[:, alt2], met[:, alt2] if met is not None and met.ndim == 3 else None)
            Xp_alt_l.append(np.concatenate([ep_alt.x_phys, ep_alt.x_extra_phys], axis=0))
            Xs_alt_l.append(ep_alt.x_seq)
            Xsp_alt_l.append(ep_alt.x_spatial)

            y_l.append(CLASSES.index(key))
            nf_l.append(n_f)
            spec_l.append(str(r.get("physical_specimen_id") or computed_raw_sha))
            dev_l.append(str(r.get("device_id") or r.get("station_id") or r.get("device_pseudonym") or "unknown"))
            sess_l.append(str(r.get("session_id") or r.get("shift_id") or "unknown"))
            sha_l.append(computed_raw_sha)

        policy.assert_training_allowed(
            verified_records,
            context="run_colab_gen6_pipeline.pre_fit",
            require_non_empty=True,
        )

        active_contact_shas = [str(vr.get("active_contact_tactile_sha256") or "").strip().lower() for vr in verified_records]
        batch_ids = [str(vr.get("batch_id") or "").strip() for vr in verified_records]
        recorded_utcs = [str(extract_episode_utc_raw(vr) or "").strip() for vr in verified_records]
        episode_ids = [str(vr.get("episode_id") or f"ep_{i:04d}").strip() for i, vr in enumerate(verified_records)]
        episode_roles = ["train"] * len(verified_records)

        cache_arrays: Dict[str, Any] = {
            "Xp_4f": np.stack(Xp_4f_l), "Xs_4f": np.stack(Xs_4f_l), "Xsp_4f": np.stack(Xsp_4f_l),
            "Xp_2f_top": np.stack(Xp_top_l), "Xs_2f_top": np.stack(Xs_top_l), "Xsp_2f_top": np.stack(Xsp_top_l),
            "Xp_2f_im": np.stack(Xp_im_l), "Xs_2f_im": np.stack(Xs_im_l), "Xsp_2f_im": np.stack(Xsp_im_l),
            "Xp_2f_alt": np.stack(Xp_alt_l), "Xs_2f_alt": np.stack(Xs_alt_l), "Xsp_2f_alt": np.stack(Xsp_alt_l),
            "y": np.array(y_l, dtype=np.int64),
            "n_fingers_raw": np.array(nf_l, dtype=np.int64),
            "specimen_ids": np.array(spec_l, dtype=object),
            "device_ids": np.array(dev_l, dtype=object),
            "session_ids": np.array(sess_l, dtype=object),
            "ep_shas": np.array(sha_l, dtype=object),
            "active_contact_shas": np.array(active_contact_shas, dtype=object),
            "batch_ids": np.array(batch_ids, dtype=object),
            "recorded_utcs": np.array(recorded_utcs, dtype=object),
            "episode_ids": np.array(episode_ids, dtype=object),
            "episode_roles": np.array(episode_roles, dtype=object),
        }

        tp_attest = policy.build_feature_cache_attestation(
            cache_arrays,
            records=verified_records,
            episode_roles=episode_roles,
            context="run_colab_gen6_pipeline.build_cache",
        )

        feat_cache_npz.parent.mkdir(parents=True, exist_ok=True)
        manifest_json.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feat_cache_npz, **cache_arrays)
        ds_fp = hashlib.sha256(",".join(sorted(sha_l)).encode("utf-8")).hexdigest()
        manifest = {
            "hf_dataset": hf_dataset_id,
            "hf_revision": resolved_hf_rev,
            "dataset_sha256_fingerprint": ds_fp,
            "preprocessing_version": "tacnet_v2_extract_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "total_episodes": int(len(y_l)),
            "unique_specimen_ids": int(len(set(spec_l))),
            "class_counts": {CLASSES[i]: int((cache_arrays["y"] == i).sum()) for i in range(len(CLASSES))},
            "finger_counts": {str(k): int(v) for k, v in Counter(cache_arrays["n_fingers_raw"].tolist()).items()},
            "device_counts": dict(Counter(dev_l)),
            "training_protection": tp_attest,
        }
        manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Cached features to {feat_cache_npz} | episodes={len(y_l)} | unique_specimens={len(set(spec_l))}")
        return cache_arrays, manifest, resolved_hf_rev, rev_short, policy


def main() -> None:
    # Mount Google Drive for durable storage
    if DRIVE_ROOT_OVERRIDE:
        DRIVE_ROOT = Path(DRIVE_ROOT_OVERRIDE)
    else:
        try:
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
            DRIVE_ROOT = Path("/content/drive/MyDrive/paxini_ces_ws_d")
        except Exception as e:
            print(f"[WARN] Not running in Colab or Drive mount skipped: {e}")
            DRIVE_ROOT = Path("/content/paxini_ces_ws_d")

    # Always verify protection policy BEFORE creating dirs or touching caches
    policy = TrainingProtectionPolicy.load()

    for sub in ["hf_cache", "feature_cache", "checkpoints", "artifacts", "results", "manifests"]:
        (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("=== HARDWARE CHECK ===")
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("[WARN] No GPU attached! Go to Runtime -> Change runtime type -> T4/L4/A100 GPU for fast training.")
    print(f"Durable Drive root: {DRIVE_ROOT}")

    # ==================== CELL 2 ====================
    if REPO_DIR_OVERRIDE:
        REPO_DIR = Path(REPO_DIR_OVERRIDE)
        REPO_SHA = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
        print(f"Using local paxini-grip @ {REPO_SHA} ({REPO_DIR})")
    else:
        REPO_DIR = Path("/content/paxini-grip")
        if not REPO_DIR.exists():
            subprocess.run(["git", "clone", "--depth", "50", REPO_URL, str(REPO_DIR)], check=True)
        else:
            subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "checkout", REPO_REF], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)
        REPO_SHA = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
        print(f"Checked out paxini-grip @ {REPO_SHA}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "scikit-learn", "scipy"], check=True)
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    # ==================== CELL 3 ====================
    cache_data, manifest, RESOLVED_HF_REV, REV_SHORT, policy = load_or_build_gen6_feature_cache(
        drive_root=DRIVE_ROOT,
        hf_revision=HF_REVISION,
        hf_dataset_id=HF_DATASET_ID,
        hf_snapshot_override=HF_SNAPSHOT_OVERRIDE,
        smoke_test_max_zips=SMOKE_TEST_MAX_ZIPS,
        force_rerun=FORCE_RERUN,
    )
    policy.verify_feature_cache(
        cache_data,
        manifest,
        context="run_colab_gen6_pipeline.main",
        required_array_keys=_GEN6_CACHE_REQUIRED_KEYS,
        allow_eval_episodes=False,
    )

    Xp_4f, Xs_4f, Xsp_4f = cache_data["Xp_4f"], cache_data["Xs_4f"], cache_data["Xsp_4f"]
    Xp_2f_top, Xs_2f_top, Xsp_2f_top = cache_data["Xp_2f_top"], cache_data["Xs_2f_top"], cache_data["Xsp_2f_top"]
    Xp_2f_im, Xs_2f_im, Xsp_2f_im = cache_data["Xp_2f_im"], cache_data["Xs_2f_im"], cache_data["Xsp_2f_im"]
    Xp_2f_alt, Xs_2f_alt, Xsp_2f_alt = cache_data["Xp_2f_alt"], cache_data["Xs_2f_alt"], cache_data["Xsp_2f_alt"]
    y = cache_data["y"]
    n_fingers_raw = cache_data["n_fingers_raw"]
    specimen_ids = cache_data["specimen_ids"].tolist()
    device_ids = cache_data["device_ids"].tolist()
    session_ids = cache_data["session_ids"].tolist()
    ep_shas = cache_data["ep_shas"].tolist()

    print("Class counts:", manifest["class_counts"])
    print("Finger counts (raw):", manifest["finger_counts"])
    print("Device counts:", manifest["device_counts"])

    # ==================== CELL 4 ====================
    #@title 4. Grouped Splits (Auto-loads WS-B splits_latest.json if present; else EXPLORATORY)
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from scipy.optimize import minimize_scalar

    WSB_SPLITS_PATH = DRIVE_ROOT / "splits_latest.json"
    final_holdout_mask = np.zeros(len(y), dtype=bool)

    if WSB_SPLITS_PATH.exists():
        sp_data = json.loads(WSB_SPLITS_PATH.read_text(encoding="utf-8"))
        SPLIT_PROTOCOL = f"WS-B_OFFICIAL ({sp_data.get('version', 'unknown')})"
        holdout_shas = set(s.lower() for s in sp_data.get("final_holdout_shas", []))
        for i, sha in enumerate(ep_shas):
            if sha.lower() in holdout_shas:
                final_holdout_mask[i] = True
        # Build folds from WS-B fold map (strictly excluding final_holdout)
        fold_map = sp_data.get("fold_by_sha", {})
        eval_idx = np.where(~final_holdout_mask)[0]
        fold_ids = np.array([int(fold_map.get(ep_shas[i].lower(), -1)) for i in eval_idx])
        unique_folds = sorted([f for f in set(fold_ids.tolist()) if f >= 0])
        FOLDS = [(eval_idx[fold_ids != f], eval_idx[fold_ids == f]) for f in unique_folds]
        print(f"Loaded WS-B OFFICIAL splits: {len(FOLDS)} folds, {int(final_holdout_mask.sum())} episodes locked out in final_holdout.")
    else:
        SPLIT_PROTOCOL = "EXPLORATORY (pre-WS-B provisional StratifiedGroupKFold by physical_specimen_id)"
        n_groups = len(set(specimen_ids))
        n_splits = 5 if SMOKE_TEST_MAX_ZIPS is None else max(2, min(5, n_groups))
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        FOLDS = list(sgkf.split(np.zeros(len(y)), y, specimen_ids))
        print(f"[PROVISIONAL] {WSB_SPLITS_PATH} not found -> using {SPLIT_PROTOCOL}")

    EVAL_MASK = ~final_holdout_mask
    REAL_2F_MASK = (n_fingers_raw == 2) & EVAL_MASK
    REAL_4F_MASK = (n_fingers_raw >= 4) & EVAL_MASK
    print(f"Active eval episodes: {int(EVAL_MASK.sum())} | Real-4F: {int(REAL_4F_MASK.sum())} | Real-2F: {int(REAL_2F_MASK.sum())}")

    def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
        z = np.asarray(logits, dtype=np.float64)
        yt = np.asarray(targets, dtype=np.int64)
        if len(yt) < 10:
            return 1.0
        def _nll(t):
            s = z / max(float(t), 1e-3)
            s = s - s.max(axis=1, keepdims=True)
            return float(np.mean(np.log(np.sum(np.exp(s), axis=1) + 1e-12) - s[np.arange(len(yt)), yt]))
        res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
        return float(res.x) if res.success and np.isfinite(res.x) else 1.0

    def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
        s = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-3)
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / np.sum(e, axis=1, keepdims=True)

    def compute_full_metrics(logits: np.ndarray, targets: np.ndarray, temp: float = 1.0) -> dict:
        if len(targets) == 0:
            return {"status": "UNKNOWN (0 samples)"}
        probs = softmax_np(logits, temp)
        preds = probs.argmax(axis=1)
        j_acc = float(accuracy_score(targets, preds))
        j_f1 = float(f1_score(targets, preds, average="macro"))
        p_sku = np.stack([probs[:, 0] + probs[:, 1], probs[:, 2] + probs[:, 3], probs[:, 4] + probs[:, 5]], axis=1)
        p_fr = np.stack([probs[:, 0] + probs[:, 2] + probs[:, 4], probs[:, 1] + probs[:, 3] + probs[:, 5]], axis=1)
        sku_acc = float(accuracy_score(targets // 2, p_sku.argmax(axis=1)))
        blind_fr_acc = float(accuracy_score(targets % 2, p_fr.argmax(axis=1)))
        known_fr = np.array([0 if probs[i, 2 * (targets[i] // 2)] >= probs[i, 2 * (targets[i] // 2) + 1] else 1 for i in range(len(targets))])
        known_fr_acc = float(accuracy_score(targets % 2, known_fr))
        # NLL, Brier, ECE (10 bins)
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0))))
        onehot = np.eye(probs.shape[1])[targets]
        brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
        conf = probs.max(axis=1)
        correct = (preds == targets).astype(np.float64)
        ece = 0.0
        for b in range(10):
            lo, hi = b / 10.0, (b + 1) / 10.0
            m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
            if np.any(m):
                ece += float(m.mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
        # Accuracy vs coverage at 0.6 / 0.8 confidence abstention
        cov80 = conf >= 0.80
        acc_cov80 = float(correct[cov80].mean()) if np.any(cov80) else None
        return {
            "n": int(len(targets)),
            "joint_6class_acc": round(j_acc, 4),
            "joint_6class_macro_f1": round(j_f1, 4),
            "blind_3sku_acc": round(sku_acc, 4),
            "blind_freshness_acc": round(blind_fr_acc, 4),
            "known_sku_freshness_acc": round(known_fr_acc, 4),
            "nll": round(nll, 4),
            "brier": round(brier, 4),
            "ece": round(ece, 4),
            "coverage_at_conf80": round(float(cov80.mean()), 4),
            "acc_at_conf80": round(acc_cov80, 4) if acc_cov80 is not None else "UNKNOWN",
        }

    RESULTS_DIR = DRIVE_ROOT / "results"
    ARTIFACTS_DIR = DRIVE_ROOT / "artifacts"
    CKPT_DIR = DRIVE_ROOT / "checkpoints"
    RESULTS = {}

    # ==================== CELL 5 ====================
    #@title 5. Candidate G5: Frozen Shipped Gen 5 Exact Reproduction & Parity
    g5_res_path = RESULTS_DIR / f"G5_{REV_SHORT}.json"
    if "G5" in RUN_CANDIDATES:
        if g5_res_path.exists() and not FORCE_RERUN:
            RESULTS["G5"] = json.loads(g5_res_path.read_text(encoding="utf-8"))
            print("Loaded cached G5 result:", RESULTS["G5"]["summary"])
        else:
            g5_model = TacNetV2.load(REPO_DIR / "models/bakery_tacnet_v2.npz")
            t_temp = float(g5_model.temperature[0]) if hasattr(g5_model, "temperature") else float((getattr(g5_model, "metrics", {}) or {}).get("temperature", 1.0))

            def _run_np(model, Xp, Xs, Xsp):
                t_start = time.perf_counter()
                lgs = np.stack([model.forward(Xp[i], Xs[i], Xsp[i])[0] for i in range(len(Xp))], axis=0)
                ms_per_ep = (time.perf_counter() - t_start) * 1000.0 / max(len(Xp), 1)
                return lgs, round(ms_per_ep, 4)

            eval_indices = np.where(EVAL_MASK)[0]
            lg4, lat4 = _run_np(g5_model, Xp_4f[eval_indices], Xs_4f[eval_indices], Xsp_4f[eval_indices])
            lg2_top, lat2 = _run_np(g5_model, Xp_2f_top[eval_indices], Xs_2f_top[eval_indices], Xsp_2f_top[eval_indices])
            lg2_im, _ = _run_np(g5_model, Xp_2f_im[eval_indices], Xs_2f_im[eval_indices], Xsp_2f_im[eval_indices])

            m_4f = compute_full_metrics(lg4, y[eval_indices], temp=t_temp)
            m_2f_top = compute_full_metrics(lg2_top, y[eval_indices], temp=t_temp)
            m_2f_im = compute_full_metrics(lg2_im, y[eval_indices], temp=t_temp)
            if np.any(REAL_2F_MASK):
                r2_idx = np.where(REAL_2F_MASK)[0]
                lg_r2, _ = _run_np(g5_model, Xp_4f[r2_idx], Xs_4f[r2_idx], Xsp_4f[r2_idx])
                m_real2f = compute_full_metrics(lg_r2, y[r2_idx], temp=t_temp)
            else:
                m_real2f = {"status": "UNKNOWN (0 real 2F episodes in dataset)"}

            RESULTS["G5"] = {
                "candidate": "G5",
                "hypothesis": "Reproduce frozen shipped Gen 5 weights exactly on current pinned dataset revision.",
                "split_protocol": SPLIT_PROTOCOL,
                "dataset_revision": RESOLVED_HF_REV,
                "independent_specimens": int(len(set(specimen_ids[i] for i in eval_indices))),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "metrics_4f": m_4f,
                "metrics_sim2f_strongest": m_2f_top,
                "metrics_sim2f_index_middle": m_2f_im,
                "metrics_real2f": m_real2f,
                "cpu_latency_ms": lat4,
                "summary": f"4F={m_4f['joint_6class_acc']} | sim2F(top)={m_2f_top['joint_6class_acc']} | sim2F(I+M)={m_2f_im['joint_6class_acc']}",
            }
            g5_res_path.write_text(json.dumps(RESULTS["G5"], indent=2), encoding="utf-8")
            print("G5 DONE:", RESULTS["G5"]["summary"])

    # ==================== CELL 6 ====================
    #@title 6. Candidate G6-D: Classical Mechanical-Feature Baselines (ExtraTrees / HistGBDT / Linear)
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    g6d_res_path = RESULTS_DIR / f"G6-D_{REV_SHORT}.json"
    if "G6-D" in RUN_CANDIDATES:
        if g6d_res_path.exists() and not FORCE_RERUN:
            RESULTS["G6-D"] = json.loads(g6d_res_path.read_text(encoding="utf-8"))
            print("Loaded cached G6-D result:", RESULTS["G6-D"]["summary"])
        else:
            models_spec = {
                "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
                "HistGBDT": lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED),
                "LinearL2": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=SEED)),
            }
            sub_results = {}
            best_name, best_2f = None, -1.0
            for mname, mfn in models_spec.items():
                oof_4f = np.zeros((len(y), len(CLASSES)), dtype=np.float64)
                oof_top = np.zeros((len(y), len(CLASSES)), dtype=np.float64)
                oof_im = np.zeros((len(y), len(CLASSES)), dtype=np.float64)
                for tr, va in FOLDS:
                    # Train on 4F + sim-2F Index+Middle + sim-2F top2 combined (strictly within train fold!)
                    Xtr = np.concatenate([Xp_4f[tr], Xp_2f_top[tr], Xp_2f_im[tr]], axis=0)
                    ytr = np.concatenate([y[tr], y[tr], y[tr]], axis=0)
                    clf = mfn()
                    clf.fit(Xtr, ytr)
                    def _full_log_proba(model_clf, X_arr):
                        p_sub = np.clip(model_clf.predict_proba(X_arr), 1e-9, 1.0)
                        p_full = np.full((len(X_arr), len(CLASSES)), 1e-9, dtype=np.float64)
                        for j, cls_id in enumerate(model_clf.classes_):
                            p_full[:, int(cls_id)] = p_sub[:, j]
                        p_full /= p_full.sum(axis=1, keepdims=True)
                        return np.log(np.clip(p_full, 1e-9, 1.0))
                    oof_4f[va] = _full_log_proba(clf, Xp_4f[va])
                    oof_top[va] = _full_log_proba(clf, Xp_2f_top[va])
                    oof_im[va] = _full_log_proba(clf, Xp_2f_im[va])
                ev = np.where(EVAL_MASK)[0]
                m4 = compute_full_metrics(oof_4f[ev], y[ev])
                m2t = compute_full_metrics(oof_top[ev], y[ev])
                m2i = compute_full_metrics(oof_im[ev], y[ev])
                sub_results[mname] = {"4f": m4, "sim2f_top": m2t, "sim2f_im": m2i}
                print(f"G6-D [{mname}]: 4F={m4['joint_6class_acc']} | sim2F(top)={m2t['joint_6class_acc']} | sim2F(I+M)={m2i['joint_6class_acc']}")
                if m2i["joint_6class_acc"] > best_2f:
                    best_2f, best_name = m2i["joint_6class_acc"], mname

            RESULTS["G6-D"] = {
                "candidate": "G6-D",
                "hypothesis": "Classical mechanical-feature models trained on multi-view (4F + top2F + Index+Middle) may resist overfitting on small specimen counts.",
                "best_classical": best_name,
                "split_protocol": SPLIT_PROTOCOL,
                "dataset_revision": RESOLVED_HF_REV,
                "independent_specimens": int(len(set(specimen_ids[i] for i in np.where(EVAL_MASK)[0]))),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "metrics_4f": sub_results[best_name]["4f"],
                "metrics_sim2f_strongest": sub_results[best_name]["sim2f_top"],
                "metrics_sim2f_index_middle": sub_results[best_name]["sim2f_im"],
                "metrics_real2f": {"status": "UNKNOWN (0 real 2F episodes in dataset)"} if not np.any(REAL_2F_MASK) else "SEE_REAL2F",
                "all_classical": sub_results,
                "cpu_latency_ms": "UNKNOWN",
                "summary": f"Best={best_name} | 4F={sub_results[best_name]['4f']['joint_6class_acc']} | sim2F(I+M)={sub_results[best_name]['sim2f_im']['joint_6class_acc']}",
            }
            g6d_res_path.write_text(json.dumps(RESULTS["G6-D"], indent=2), encoding="utf-8")
            print("G6-D DONE:", RESULTS["G6-D"]["summary"])

    # ==================== CELL 7 ====================
    #@title 7. Shared Resumable GPU Trainer for G6-A, G6-B, G6-C (+ Pure-NumPy Export & Parity Check)
    import torch
    import torch.nn.functional as F

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _fit_norm_stats(Xp_tr, Xs_tr, Xsp_tr):
        pm = Xp_tr.mean(axis=0).astype(np.float32)
        ps = np.maximum(Xp_tr.std(axis=0), 1e-4).astype(np.float32)
        sm = Xs_tr.mean(axis=(0, 2)).astype(np.float32)
        ss = np.maximum(Xs_tr.std(axis=(0, 2)), 1e-4).astype(np.float32)
        spm = Xsp_tr.mean(axis=(0, 2)).astype(np.float32)
        sps = np.maximum(Xsp_tr.std(axis=(0, 2)), 1e-4).astype(np.float32)
        return (pm, ps, sm, ss, spm, sps)

    def _norm_apply(Xp, Xs, Xsp, st):
        pm, ps, sm, ss, spm, sps = st
        return (
            np.clip((Xp - pm) / ps, -8.0, 8.0).astype(np.float32),
            np.clip((Xs - sm[None, :, None]) / ss[None, :, None], -8.0, 8.0).astype(np.float32),
            np.clip((Xsp - spm[None, :, None]) / sps[None, :, None], -8.0, 8.0).astype(np.float32),
        )

    def train_tacnet_variant(
        variant_name: str,
        hypothesis: str,
        *,
        include_im_pair: bool = False,
        cross_device_jitter: bool = False,
        multitask_aux: bool = False,
        class_balanced: bool = True,
    ):
        res_path = RESULTS_DIR / f"{variant_name}_{REV_SHORT}.json"
        if res_path.exists() and not FORCE_RERUN:
            res = json.loads(res_path.read_text(encoding="utf-8"))
            print(f"Loaded cached {variant_name}: {res['summary']}")
            return res

        t0 = time.time()
        oof_4f = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        oof_top = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        oof_im = np.zeros((len(y), len(CLASSES)), dtype=np.float32)

        # Class weights for balanced training
        counts = np.bincount(y[EVAL_MASK], minlength=len(CLASSES)).astype(np.float32)
        n_present = max(int((counts > 0).sum()), 1)
        cw = np.where(counts > 0, counts.sum() / np.maximum(counts * n_present, 1.0), 0.0).astype(np.float32) if class_balanced else np.ones(len(CLASSES), dtype=np.float32)
        cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)

        def _fit_one(tr_idx, va_idx, seed_offset=0):
            torch.manual_seed(SEED + seed_offset)
            np.random.seed(SEED + seed_offset)

            # Assemble multi-view training set strictly from tr_idx
            xp_parts = [Xp_4f[tr_idx], Xp_2f_top[tr_idx], Xp_2f_alt[tr_idx]]
            xs_parts = [Xs_4f[tr_idx], Xs_2f_top[tr_idx], Xs_2f_alt[tr_idx]]
            xsp_parts = [Xsp_4f[tr_idx], Xsp_2f_top[tr_idx], Xsp_2f_alt[tr_idx]]
            y_parts = [y[tr_idx], y[tr_idx], y[tr_idx]]
            if include_im_pair:
                xp_parts.append(Xp_2f_im[tr_idx])
                xs_parts.append(Xs_2f_im[tr_idx])
                xsp_parts.append(Xsp_2f_im[tr_idx])
                y_parts.append(y[tr_idx])

            Xp_tr = np.concatenate(xp_parts, axis=0)
            Xs_tr = np.concatenate(xs_parts, axis=0)
            Xsp_tr = np.concatenate(xsp_parts, axis=0)
            y_tr = np.concatenate(y_parts, axis=0)

            st = _fit_norm_stats(Xp_tr, Xs_tr, Xsp_tr)
            xp_n, xs_n, xsp_n = _norm_apply(Xp_tr, Xs_tr, Xsp_tr, st)

            xp_t = torch.from_numpy(xp_n).to(DEVICE)
            xs_t = torch.from_numpy(xs_n).to(DEVICE)
            xsp_t = torch.from_numpy(xsp_n).to(DEVICE)
            y_t = torch.from_numpy(y_tr).to(DEVICE)

            model = build_torch_tacnet_v2(len(CLASSES)).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

            best_val_loss = float("inf")
            best_sd = None
            no_imp = 0

            if va_idx is not None:
                vx4 = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_4f[va_idx], Xs_4f[va_idx], Xsp_4f[va_idx], st)]
                vx2 = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_2f_im[va_idx], Xs_2f_im[va_idx], Xsp_2f_im[va_idx], st)]
                vy_t = torch.from_numpy(y[va_idx]).to(DEVICE)

            n_tot = len(y_tr)
            bs = 128
            for ep in range(EPOCHS):
                model.train()
                perm = torch.randperm(n_tot, device=DEVICE)
                for i in range(0, n_tot, bs):
                    idx = perm[i : i + bs]
                    if len(idx) < 4:
                        continue
                    bxp, bxs, bxsp, by = xp_t[idx], xs_t[idx], xsp_t[idx], y_t[idx]
                    if cross_device_jitter:
                        # Cross-device gain/offset augmentation + temporal roll
                        scale = 1.0 + 0.10 * torch.randn((len(idx), 1), device=DEVICE)
                        bxp = bxp * scale + 0.05 * torch.randn_like(bxp)
                        bxs = bxs * scale.unsqueeze(-1) + 0.04 * torch.randn_like(bxs)
                        bxsp = bxsp * scale.unsqueeze(-1) + 0.04 * torch.randn_like(bxsp)
                    lg, _ = model(bxp, bxs, bxsp)
                    loss = F.cross_entropy(lg, by, weight=cw_t, label_smoothing=0.05)
                    if multitask_aux:
                        # Explicit marginal 3-SKU + 2-freshness + SKU-conditioned freshness losses
                        probs = F.softmax(lg, dim=1)
                        p_sku = torch.stack([probs[:, 0]+probs[:, 1], probs[:, 2]+probs[:, 3], probs[:, 4]+probs[:, 5]], dim=1)
                        p_fr = torch.stack([probs[:, 0]+probs[:, 2]+probs[:, 4], probs[:, 1]+probs[:, 3]+probs[:, 5]], dim=1)
                        loss_sku = F.nll_loss(torch.log(p_sku.clamp_min(1e-7)), by // 2)
                        loss_fr = F.nll_loss(torch.log(p_fr.clamp_min(1e-7)), by % 2)
                        loss = loss + 0.35 * loss_sku + 0.35 * loss_fr
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if va_idx is not None and (ep >= 25 or ep == EPOCHS - 1):
                    model.eval()
                    with torch.no_grad():
                        vlg4, _ = model(*vx4)
                        vlg2, _ = model(*vx2)
                        vloss = 0.5 * F.cross_entropy(vlg4, vy_t).item() + 0.5 * F.cross_entropy(vlg2, vy_t).item()
                    if vloss < best_val_loss - 1e-4:
                        best_val_loss = vloss
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= EARLY_STOP_PATIENCE:
                            break

            if best_sd is not None:
                model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})
            model.eval()
            return model, st

        for fi, (tr, va) in enumerate(FOLDS):
            m, st = _fit_one(tr, va, seed_offset=fi)
            with torch.no_grad():
                for arrs, target_buf in [
                    ((Xp_4f[va], Xs_4f[va], Xsp_4f[va]), oof_4f),
                    ((Xp_2f_top[va], Xs_2f_top[va], Xsp_2f_top[va]), oof_top),
                    ((Xp_2f_im[va], Xs_2f_im[va], Xsp_2f_im[va]), oof_im),
                ]:
                    nx = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(*arrs, st)]
                    target_buf[va] = m(*nx)[0].cpu().numpy()

        ev = np.where(EVAL_MASK)[0]
        temp = fit_temperature(np.concatenate([oof_4f[ev], oof_im[ev]], axis=0), np.concatenate([y[ev], y[ev]], axis=0))
        m4 = compute_full_metrics(oof_4f[ev], y[ev], temp=temp)
        m2t = compute_full_metrics(oof_top[ev], y[ev], temp=temp)
        m2i = compute_full_metrics(oof_im[ev], y[ev], temp=temp)

        # Fit final deployable model on all EVAL_MASK (never touching final_holdout!) & export pure-NumPy .npz
        final_m, final_st = _fit_one(ev, None, seed_offset=999)
        pm, ps, sm, ss, spm, sps = final_st
        with torch.no_grad():
            nx4 = [torch.from_numpy(a).to(DEVICE) for a in _norm_apply(Xp_4f[ev], Xs_4f[ev], Xsp_4f[ev], final_st)]
            lg_final, z_final = final_m(*nx4)
            lg_final_np = lg_final.cpu().numpy()
            z_final_np = z_final.cpu().numpy()

        # Fit simple Mahalanobis OOD on embeddings
        dim = z_final_np.shape[1]
        centroids = np.zeros((len(CLASSES), dim), dtype=np.float32)
        centered = []
        for c in range(len(CLASSES)):
            mc = y[ev] == c
            if np.any(mc):
                centroids[c] = z_final_np[mc].mean(axis=0)
                centered.append(z_final_np[mc] - centroids[c])
        diffs = np.concatenate(centered, axis=0)
        cov = (diffs.T @ diffs) / max(len(diffs) - 1, 1)
        shrink = 0.15 * float(np.trace(cov) / max(dim, 1) + 1e-6)
        inv_cov = np.linalg.inv(cov + shrink * np.eye(dim)).astype(np.float32)
        ood_thr = 21.3335  # conservative default until OOD decoy calibration

        weights = export_torch_tacnet_v2_weights(
            final_m,
            phys_mean=pm, phys_std=ps, seq_mean=sm, seq_std=ss, sp_mean=spm, sp_std=sps,
            temperature=temp, class_centroids=centroids, ood_inv_cov=inv_cov, ood_threshold=ood_thr,
        )
        meta = {
            "schema": TACNET_V2_SCHEMA,
            "architecture": TACNET_V2_ARCH,
            "model_generation": 6,
            "candidate_id": variant_name,
            "split_protocol": SPLIT_PROTOCOL,
            "dataset_revision": RESOLVED_HF_REV,
            "class_names": CLASSES,
            "display_names": dict(DEFAULT_BAKERY_DISPLAY_NAMES),
            "qa_status_map": dict(DEFAULT_BAKERY_QA_STATUS),
            "spoken_templates": dict(DEFAULT_BAKERY_SPOKEN_TEMPLATES),
            "metrics": {"4f": m4, "sim2f_top": m2t, "sim2f_im": m2i, "temperature": round(temp, 4)},
        }
        np_model = TacNetV2(weights=weights, meta=meta)
        # PyTorch vs NumPy parity check
        max_diff = max(float(np.max(np.abs(np_model.forward(Xp_4f[ev[i]], Xs_4f[ev[i]], Xsp_4f[ev[i]])[0] - lg_final_np[i]))) for i in range(min(64, len(ev))))
        assert max_diff < 1e-3, f"Export parity failed: {max_diff}"

        out_npz = ARTIFACTS_DIR / f"bakery_tacnet_{variant_name.lower()}_{REV_SHORT}.npz"
        np_model.save(out_npz)

        # Save OOF logits for G6-E multi-touch analysis
        np.savez_compressed(CKPT_DIR / f"oof_{variant_name}_{REV_SHORT}.npz", oof_4f=oof_4f, oof_top=oof_top, oof_im=oof_im, temp=np.array([temp]))

        res = {
            "candidate": variant_name,
            "hypothesis": hypothesis,
            "split_protocol": SPLIT_PROTOCOL,
            "dataset_revision": RESOLVED_HF_REV,
            "independent_specimens": int(len(set(specimen_ids[i] for i in ev))),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "train_seconds": round(time.time() - t0, 1),
            "pytorch_numpy_max_abs_diff": float(max_diff),
            "artifact_npz": str(out_npz),
            "metrics_4f": m4,
            "metrics_sim2f_strongest": m2t,
            "metrics_sim2f_index_middle": m2i,
            "metrics_real2f": {"status": "UNKNOWN (0 real 2F episodes in dataset)"} if not np.any(REAL_2F_MASK) else "SEE_REAL2F",
            "summary": f"4F={m4['joint_6class_acc']} | sim2F(top)={m2t['joint_6class_acc']} | sim2F(I+M)={m2i['joint_6class_acc']} | parity={max_diff:.2e}",
        }
        res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"{variant_name} DONE ({res['train_seconds']}s): {res['summary']}")
        return res

    if "G6-A" in RUN_CANDIDATES:
        RESULTS["G6-A"] = train_tacnet_variant(
            "G6-A",
            "TacNetV2 on cleaned, class-balanced data with early stopping.",
            include_im_pair=False, cross_device_jitter=False, multitask_aux=False, class_balanced=True,
        )

    if "G6-B" in RUN_CANDIDATES:
        RESULTS["G6-B"] = train_tacnet_variant(
            "G6-B",
            "TacNetV2 + fixed Index-Tip/Middle-Tip pair augmentation + cross-device gain/offset jitter.",
            include_im_pair=True, cross_device_jitter=True, multitask_aux=False, class_balanced=True,
        )

    if "G6-C" in RUN_CANDIDATES:
        RESULTS["G6-C"] = train_tacnet_variant(
            "G6-C",
            "G6-B + explicit multi-task marginal 3-SKU & 2-freshness auxiliary losses.",
            include_im_pair=True, cross_device_jitter=True, multitask_aux=True, class_balanced=True,
        )

    # ==================== CELL 8 ====================
    #@title 8. Candidate G6-E: Multi-Touch Aggregation & Uncertainty Evaluation + Leaderboard Export
    if "G6-E" in RUN_CANDIDATES:
        # Pick best neural candidate by sim2F Index+Middle joint accuracy
        neural_cands = [c for c in ["G6-A", "G6-B", "G6-C"] if c in RESULTS]
        if neural_cands:
            best_c = max(neural_cands, key=lambda c: RESULTS[c]["metrics_sim2f_index_middle"]["joint_6class_acc"])
            oof_d = np.load(CKPT_DIR / f"oof_{best_c}_{REV_SHORT}.npz")
            oof_im = oof_d["oof_im"]
            temp = float(oof_d["temp"][0])
            # Group repeated observations by specimen_id to measure 2-touch / 3-touch fusion where >=2 touches exist
            from collections import defaultdict
            by_spec = defaultdict(list)
            for i in np.where(EVAL_MASK)[0]:
                by_spec[specimen_ids[i]].append(i)
            multi_specs = {k: v for k, v in by_spec.items() if len(v) >= 2}
            if len(multi_specs) >= 10:
                y_mt, lg_1, lg_2, lg_3 = [], [], [], []
                for k, idxs in multi_specs.items():
                    y_mt.append(y[idxs[0]])
                    lg_1.append(oof_im[idxs[0]])
                    lg_2.append(oof_im[idxs[:2]].mean(axis=0))
                    lg_3.append(oof_im[idxs[:min(3, len(idxs))]].mean(axis=0))
                y_mt = np.array(y_mt)
                mt_res = {
                    "base_candidate": best_c,
                    "multi_touch_specimens": len(multi_specs),
                    "touch_1_im": compute_full_metrics(np.stack(lg_1), y_mt, temp=temp),
                    "touch_2_im": compute_full_metrics(np.stack(lg_2), y_mt, temp=temp),
                    "touch_3_im": compute_full_metrics(np.stack(lg_3), y_mt, temp=temp),
                }
            else:
                mt_res = {"base_candidate": best_c, "status": f"UNKNOWN (only {len(multi_specs)} repeated specimens in current dataset)"}
            RESULTS["G6-E"] = {
                "candidate": "G6-E",
                "hypothesis": "Multi-touch logit aggregation + confidence abstention on best validated neural candidate.",
                "split_protocol": SPLIT_PROTOCOL,
                "dataset_revision": RESOLVED_HF_REV,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "multitouch": mt_res,
                "summary": f"Base={best_c} | multi_touch={mt_res.get('status', 'MEASURED')}",
            }
            (RESULTS_DIR / f"G6-E_{REV_SHORT}.json").write_text(json.dumps(RESULTS["G6-E"], indent=2), encoding="utf-8")
            print("G6-E DONE:", RESULTS["G6-E"]["summary"])

    # Write machine-readable & markdown leaderboard to Google Drive
    lb_json = RESULTS_DIR / f"leaderboard_{REV_SHORT}.json"
    lb_md = RESULTS_DIR / f"leaderboard_{REV_SHORT}.md"
    lb_json.write_text(json.dumps({"manifest": manifest, "split_protocol": SPLIT_PROTOCOL, "results": RESULTS}, indent=2), encoding="utf-8")

    lines = [
        f"# PAXINI-CES-ML-001 — Colab GPU Leaderboard ({REV_SHORT})",
        f"Protocol: **{SPLIT_PROTOCOL}** | HF Revision: `{RESOLVED_HF_REV}` | Updated UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "| Candidate | 4F Joint / F1 | 4F ID / BlindFr / KnownFr | Sim2F(Top) Joint / F1 | Sim2F(I+M) Joint / F1 | Real2F | ECE / Brier / NLL | Cov@0.80 / Acc@0.80 | Parity |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in ["G5", "G6-D", "G6-A", "G6-B", "G6-C"]:
        if cid not in RESULTS:
            continue
        r = RESULTS[cid]
        m4 = r["metrics_4f"]
        m2t = r["metrics_sim2f_strongest"]
        m2i = r["metrics_sim2f_index_middle"]
        r2 = r["metrics_real2f"]
        r2_s = r2.get("status", str(r2.get("joint_6class_acc", "UNKNOWN"))) if isinstance(r2, dict) else str(r2)
        par = f"{r['pytorch_numpy_max_abs_diff']:.2e}" if "pytorch_numpy_max_abs_diff" in r else "N/A"
        lines.append(
            f"| **{cid}** | {m4['joint_6class_acc']} / {m4['joint_6class_macro_f1']} | "
            f"{m4['blind_3sku_acc']} / {m4['blind_freshness_acc']} / {m4['known_sku_freshness_acc']} | "
            f"{m2t['joint_6class_acc']} / {m2t['joint_6class_macro_f1']} | "
            f"{m2i['joint_6class_acc']} / {m2i['joint_6class_macro_f1']} | "
            f"{r2_s} | {m2i['ece']} / {m2i['brier']} / {m2i['nll']} | "
            f"{m2i['coverage_at_conf80']} / {m2i['acc_at_conf80']} | {par} |"
        )

    lb_text = "\n".join(lines) + "\n"
    lb_md.write_text(lb_text, encoding="utf-8")
    print("\n" + lb_text)
    print(f"All artifacts saved to {DRIVE_ROOT}")


if __name__ == "__main__":
    main()
