"""Wearable Visuo-Tactile Dataset Recorder (91 Hz Full-Rate ML Episode Exporter).

Captures synchronized multimodal episodes from the Paxini GEN4 wearable glove (+ optional webcam,
disabled by default):
  - ``tactile_taxels``   : ``(T, F, N_taxels, 3)`` int16 — full 91 Hz 3-axis distributed taxels
  - ``resultant_wrench`` : ``(T, F, 3)`` float32 — full 91 Hz resultant (Fx, Fy, Fz) in Newtons
  - ``contact_metrics``  : ``(T, F, 3)`` float32 — (area_mm2, peak_kpa, shear_n)
  - ``aruco_uv``         : ``(T, F, 2)`` float32 — synchronized 30 fps ArUco fingertip coords
  - ``timestamps_s``     : ``(T,)`` float64 — episode-relative timestamps
  - ``phase_labels``     : ``(T,)`` int8 — 6-phase tactile interaction segmentation
  - Full 22-field durable metadata schema + automated QC (`GOLD`, `SILVER`, `UNLABELLED`,
    `REJECTED`, `REVIEW`) with quarantine retention routing (never silently discarding recordings)
  - Atomic disk writes (temp file + ``fsync`` + ``os.replace``) for crash/power-loss safety.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .episode_qc import (
    FORBIDDEN_GT_SOURCES,
    GOLD_GT_SOURCES,
    QCConfig,
    QCResult,
    QC_STATUS_GOLD,
    QC_STATUS_SILVER,
    QC_STATUS_UNLABELLED,
    RETENTION_BUCKETS,
    SILVER_GT_SOURCES,
    build_episode_record,
    compute_raw_tactile_sha256,
    evaluate_episode_qc,
    normalize_legacy_episode_meta,
    pseudonymize_identifier,
    segment_six_phases,
)

DEFAULT_DATASET_DIR = Path("data/datasets/wearable_qa")


def _safe_float(v: object) -> Optional[float]:
    try:
        f = float(v)  # type: ignore[arg-type]
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text with fsync so power loss never corrupts JSON/manifests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_savez_compressed(path: Path, **arrays: np.ndarray) -> None:
    """Atomically write a compressed `.npz` archive with fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class VisuoTactileDatasetRecorder:
    """Streams real-hardware press episodes into durable 22-field `.npz` + JSON datasets."""

    def __init__(
        self,
        root_dir: Path = DEFAULT_DATASET_DIR,
        *,
        task: str = "wearable_bread_qa",
        finger_names: Sequence[str] = ("Ring-Tip", "Little-Tip"),
        n_taxels: int = 85,
        device_id: str = "",
        session_id: str = "",
        calibration_version: str = "cal_v1",
        software_version: str = "0.1.0",
        model_version: str = "none",
        pseudonymize_ids: bool = False,
        qc_config: Optional[QCConfig] = None,
    ):
        self.root_dir = Path(root_dir)
        self.episodes_dir = self.root_dir / "episodes"
        self.manifest_path = self.root_dir / "manifest.json"
        self.task = task
        self.finger_names = list(finger_names)
        self.n_taxels = int(n_taxels)
        self.device_id = str(device_id or "dev_local")
        self.session_id = str(session_id or f"sess_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
        self.calibration_version = str(calibration_version)
        self.software_version = str(software_version)
        self.model_version = str(model_version)
        self.pseudonymize_ids = bool(pseudonymize_ids)
        self.qc_config = qc_config or QCConfig()

        self.episode_count = 0
        self.total_frames = 0
        self._episodes_index: List[Dict[str, object]] = []
        self._seen_episode_ids: Set[str] = set()
        self._seen_content_hashes: Set[str] = set()
        self._load_existing_manifest()

    def _load_existing_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            eps = raw.get("episodes", [])
            if isinstance(eps, list):
                self._episodes_index = list(eps)
                self.episode_count = len(self._episodes_index)
                self.total_frames = sum(int(e.get("n_frames", 0)) for e in self._episodes_index)
                for e in self._episodes_index:
                    eid = str(e.get("episode_id") or "")
                    if eid:
                        self._seen_episode_ids.add(eid)
                    sha = str(e.get("content_sha256") or "")
                    if sha:
                        self._seen_content_hashes.add(sha)
        except Exception:
            pass

    def _resolve_gt_from_metadata(self, meta_in: Dict[str, Any]) -> Tuple[Optional[str], str]:
        """Resolve ground_truth_label & ground_truth_source without ever accepting model predictions."""
        gt_src_raw = meta_in.get("ground_truth_source")
        if gt_src_raw is not None:
            gt_src = str(gt_src_raw).strip().lower()
            if gt_src in FORBIDDEN_GT_SOURCES:
                raise ValueError(
                    f"Forbidden ground_truth_source={gt_src!r}: model predictions must NEVER be used as ground truth."
                )
        else:
            gt_src = ""

        raw_tier = str(meta_in.get("trust_tier", "")).strip().upper()
        gt_lbl_raw = meta_in.get("ground_truth_label")
        if gt_lbl_raw is None:
            # Backwards-compatible mapping for callers passing object_label + GOLD/SILVER trust_tier
            obj_lbl = meta_in.get("object_label")
            if raw_tier == "UNVERIFIED":
                gt_lbl_raw = None
                gt_src = gt_src or "unlabelled"
            elif obj_lbl is not None and str(obj_lbl).strip() and str(obj_lbl).strip().lower() != "unlabelled":
                gt_lbl_raw = str(obj_lbl).strip()
                if not gt_src:
                    if meta_in.get("was_correction"):
                        gt_src = "human_corrected"
                    elif raw_tier == "SILVER":
                        gt_src = "cross_modal_vlm_agreed"
                    elif raw_tier in ("GOLD", ""):
                        gt_src = "labeled_collection"
                    else:
                        gt_src = "unlabelled"
            else:
                gt_lbl_raw = None
                gt_src = gt_src or "unlabelled"

        if gt_lbl_raw is not None and not gt_src:
            if meta_in.get("was_correction"):
                gt_src = "human_corrected"
            elif raw_tier == "SILVER":
                gt_src = "cross_modal_vlm_agreed"
            elif raw_tier == "GOLD":
                gt_src = "human_confirmed"
            else:
                gt_src = "unlabelled"
                gt_lbl_raw = None

        return (str(gt_lbl_raw) if gt_lbl_raw is not None else None), (gt_src or "unlabelled")

    def save_episode(
        self,
        *,
        timestamps_s: Sequence[float],
        taxels_seq: Sequence[Sequence[Sequence[Tuple[int, int, int]]]],
        wrench_seq: Sequence[Sequence[Tuple[float, float, float]]],
        metrics_seq: Sequence[Sequence[Tuple[float, float, float]]],
        aruco_uv_seq: Optional[Sequence[Sequence[Tuple[float, float]]]] = None,
        keyframes_bgr: Optional[Dict[str, Optional[np.ndarray]]] = None,
        metadata: Optional[Dict[str, object]] = None,
        episode_id: Optional[str] = None,
        run_qc: bool = False,
        qc_result: Optional[QCResult] = None,
        calibration_valid: bool = True,
        sensor_comm_ok: bool = True,
        sensor_faults: Sequence[str] = (),
        camera_enabled: bool = False,
    ) -> Dict[str, object]:
        """Persist one synchronized tactile episode to `.npz` + 22-field `_meta.json` + manifest.

        When ``run_qc=True`` or ``qc_result`` is provided, routes episodes into retention buckets:
          - ``GOLD`` / ``SILVER``  -> ``episodes/``
          - ``UNLABELLED``         -> ``unlabelled/``
          - ``REVIEW``             -> ``quarantine/review/``
          - ``REJECTED``           -> ``quarantine/rejected/``
        Invalid/ambiguous episodes are separated with explicit reason codes and NEVER silently discarded.
        """
        t_len = len(timestamps_s)
        n_f = len(self.finger_names)
        if t_len == 0 or n_f == 0:
            raise ValueError("Cannot save an empty visuo-tactile episode")

        ep_num = self.episode_count + 1
        ep_id = str(episode_id).strip() if episode_id else f"ep_{ep_num:04d}"

        ts_arr = np.asarray(timestamps_s, dtype=np.float64)
        ts_rel = ts_arr - ts_arr[0]

        # Pack fixed-shape (T, F, n_taxels, 3) int16 tensor cleanly even if any sensor frame was padded/empty
        tax_arr = np.zeros((t_len, n_f, self.n_taxels, 3), dtype=np.int16)
        for ti in range(t_len):
            row = taxels_seq[ti]
            for fi in range(min(n_f, len(row))):
                pts = row[fi]
                m = min(self.n_taxels, len(pts))
                if m > 0:
                    tax_arr[ti, fi, :m, :] = np.asarray(pts[:m], dtype=np.int16)

        wrench_arr = np.asarray(wrench_seq, dtype=np.float32)
        metrics_arr = np.asarray(metrics_seq, dtype=np.float32)
        if aruco_uv_seq is not None and len(aruco_uv_seq) == t_len:
            aruco_arr = np.asarray(aruco_uv_seq, dtype=np.float32)
        else:
            aruco_arr = np.full((t_len, n_f, 2), np.nan, dtype=np.float32)

        meta_in = dict(metadata or {})
        gt_lbl, gt_src = self._resolve_gt_from_metadata(meta_in)

        seg = segment_six_phases(ts_rel, wrench_arr)
        content_sha = compute_raw_tactile_sha256(tax_arr, wrench_arr)

        resolved_qc: Optional[QCResult] = qc_result
        if resolved_qc is None and run_qc:
            resolved_qc = evaluate_episode_qc(
                timestamps_s=ts_rel,
                taxels_seq=tax_arr,
                wrench_seq=wrench_arr,
                metrics_seq=metrics_arr,
                ground_truth_label=gt_lbl,
                ground_truth_source=gt_src,
                calibration_valid=calibration_valid,
                sensor_comm_ok=sensor_comm_ok,
                sensor_faults=sensor_faults,
                episode_id=ep_id,
                seen_episode_ids=self._seen_episode_ids,
                seen_content_hashes=self._seen_content_hashes,
                content_sha256=content_sha,
                action_type=str(meta_in.get("action_type") or "squeeze"),
                config=self.qc_config,
            )

        bucket_rel = (
            resolved_qc.retention_bucket
            if resolved_qc is not None
            else RETENTION_BUCKETS.get(
                QC_STATUS_GOLD
                if gt_src in GOLD_GT_SOURCES
                else (QC_STATUS_SILVER if gt_src in SILVER_GT_SOURCES else QC_STATUS_UNLABELLED),
                "episodes",
            )
            if run_qc
            else "episodes"
        )
        bucket_dir = self.root_dir / bucket_rel
        bucket_dir.mkdir(parents=True, exist_ok=True)

        npz_rel = f"{bucket_rel}/{ep_id}.npz"
        meta_rel = f"{bucket_rel}/{ep_id}_meta.json"
        npz_path = self.root_dir / npz_rel
        _atomic_savez_compressed(
            npz_path,
            timestamps_s=ts_rel,
            tactile_taxels=tax_arr,
            resultant_wrench=wrench_arr,
            contact_metrics=metrics_arr,
            aruco_uv=aruco_arr,
            phase_labels=seg.phase_labels,
        )

        # Camera capture is optional and disabled by default unless keyframes are supplied
        saved_kf: Dict[str, str] = {}
        eff_camera = bool(camera_enabled or meta_in.get("camera_enabled", False) or bool(keyframes_bgr))
        if keyframes_bgr:
            try:
                import cv2
            except ImportError:
                cv2 = None  # type: ignore[assignment]
            if cv2 is not None:
                for tag, frame in keyframes_bgr.items():
                    if frame is not None and getattr(frame, "size", 0) > 0:
                        kf_name = f"{ep_id}_{tag}.jpg"
                        kf_path = bucket_dir / kf_name
                        cv2.imwrite(str(kf_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        saved_kf[tag] = f"{bucket_rel}/{kf_name}"

        sanitized_extra = {
            k: (_safe_float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in meta_in.items()
        }
        raw_op = str(meta_in.get("operator_id") or "")
        raw_dev = str(meta_in.get("device_id") or self.device_id)
        pred_obj = meta_in.get("prediction") if isinstance(meta_in.get("prediction"), dict) else None
        conf_obj = _safe_float(meta_in.get("confidence")) if "confidence" in meta_in else None
        derived_feats = (
            dict(meta_in.get("derived_features"))
            if isinstance(meta_in.get("derived_features"), dict)
            else (dict(meta_in.get("summary")) if isinstance(meta_in.get("summary"), dict) else {})
        )

        clean_meta = build_episode_record(
            episode_id=ep_id,
            timestamps_s=ts_rel,
            taxels_arr=tax_arr,
            wrench_arr=wrench_arr,
            finger_names=self.finger_names,
            npz_rel_path=npz_rel,
            device_id=raw_dev,
            operator_id=raw_op,
            session_id=str(meta_in.get("session_id") or meta_in.get("shift_id") or self.session_id),
            product_id=str(meta_in.get("product_id") or gt_lbl or meta_in.get("object_label") or "unspecified"),
            batch_id=str(meta_in.get("batch_id") or "") or None,
            physical_specimen_id=str(meta_in.get("physical_specimen_id") or meta_in.get("sample_id") or ep_id),
            ground_truth_label=gt_lbl,
            ground_truth_source=gt_src,
            calibration_version=str(meta_in.get("calibration_version") or self.calibration_version),
            software_version=str(meta_in.get("software_version") or self.software_version),
            model_version=str(meta_in.get("model_version") or self.model_version),
            derived_features=derived_feats,
            prediction=pred_obj,
            confidence=conf_obj,
            qc_result=resolved_qc,
            synchronisation_status=(
                dict(meta_in.get("synchronisation_status"))
                if isinstance(meta_in.get("synchronisation_status"), dict)
                else None
            ),
            phase_segmentation=seg,
            camera_enabled=eff_camera,
            pseudonymize=self.pseudonymize_ids,
            extra={
                "task": self.task,
                "keyframes": saved_kf,
                "meta_file": meta_rel,
                "tensors": {
                    "tactile_taxels": list(tax_arr.shape),
                    "resultant_wrench": list(wrench_arr.shape),
                    "contact_metrics": list(metrics_arr.shape),
                    "aruco_uv": list(aruco_arr.shape),
                    "phase_labels": list(seg.phase_labels.shape),
                },
                "pseudonymous_device_id": pseudonymize_identifier(raw_dev, namespace="dev"),
                "pseudonymous_operator_id": pseudonymize_identifier(raw_op, namespace="op") if raw_op else "",
                **sanitized_extra,
            },
        )
        # Preserve explicit legacy object_label if caller supplied one on non-QC path
        if not run_qc and "object_label" in meta_in and meta_in["object_label"] is not None:
            clean_meta["object_label"] = meta_in["object_label"]

        meta_path = self.root_dir / meta_rel
        _atomic_write_text(meta_path, json.dumps(clean_meta, indent=2, default=str))

        self.episode_count = ep_num
        self.total_frames += t_len
        self._seen_episode_ids.add(ep_id)
        self._seen_content_hashes.add(content_sha)

        qc_status_str = str(clean_meta["data_quality_status"]["status"])
        index_entry: Dict[str, object] = {
            "episode_id": ep_id,
            "object_label": clean_meta.get("object_label", "Bread"),
            "ground_truth_label": clean_meta.get("ground_truth_label"),
            "ground_truth_source": clean_meta.get("ground_truth_source"),
            "data_quality_status": qc_status_str,
            "qc_reason_codes": list(clean_meta["data_quality_status"].get("reason_codes", [])),
            "retention_bucket": bucket_rel,
            "qa_code": clean_meta.get("qa_code", "UNKNOWN"),
            "local_state": clean_meta.get("local_state", "unknown"),
            "n_frames": t_len,
            "duration_s": clean_meta["duration_s"],
            "aruco_tracked": bool(clean_meta.get("aruco_tracked", False)),
            "npz_file": npz_rel,
            "meta_file": meta_rel,
            "content_sha256": content_sha,
            "synchronisation_status": clean_meta["synchronisation_status"]["state"],
        }
        for opt_key in (
            "sample_id",
            "physical_specimen_id",
            "batch_id",
            "product_id",
            "device_id",
            "site_id",
            "session_id",
            "exploration_id",
            "step_index",
            "region",
            "action_type",
            "operator_id",
        ):
            if opt_key in clean_meta and clean_meta[opt_key] not in (None, ""):
                index_entry[opt_key] = clean_meta[opt_key]
        self._episodes_index.append(index_entry)
        self._write_manifest()
        return clean_meta

    def _write_manifest(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        by_qc: Dict[str, int] = {}
        for e in self._episodes_index:
            st = str(e.get("data_quality_status") or "GOLD")
            by_qc[st] = by_qc.get(st, 0) + 1
        payload = {
            "schema": "paxini_visuo_tactile_v2",
            "task": self.task,
            "finger_names": self.finger_names,
            "n_taxels_per_finger": self.n_taxels,
            "episode_count": self.episode_count,
            "total_frames": self.total_frames,
            "quality_counts": by_qc,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "episodes": self._episodes_index,
        }
        _atomic_write_text(self.manifest_path, json.dumps(payload, indent=2, default=str))

    def stats(self) -> Dict[str, object]:
        return {
            "root_dir": str(self.root_dir),
            "task": self.task,
            "episode_count": self.episode_count,
            "total_frames": self.total_frames,
            "n_fingers": len(self.finger_names),
            "n_taxels": self.n_taxels,
        }


def load_dataset_manifest(root_dir: Path) -> Dict[str, object]:
    """Read a recorded wearable visuo-tactile dataset manifest."""
    mpath = Path(root_dir) / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")
    return json.loads(mpath.read_text(encoding="utf-8"))


def load_episode_bundle(root_dir: Path, episode_entry: Dict[str, object]) -> Dict[str, object]:
    """Load full-rate 91 Hz `.npz` tensors, normalized 22-field metadata JSON, and RGB keyframe paths."""
    base = Path(root_dir)
    npz_path = base / str(episode_entry["npz_file"])
    meta_path = base / str(episode_entry["meta_file"])
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else dict(episode_entry)
    meta = normalize_legacy_episode_meta(meta)
    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}
    kf_paths = {
        tag: (base / str(rel))
        for tag, rel in dict(meta.get("keyframes", {})).items()
        if (base / str(rel)).exists()
    }
    return {"meta": meta, "arrays": arrays, "keyframe_paths": kf_paths}


def summarize_dataset(root_dir: Path) -> Dict[str, object]:
    """Return class balance, QC counts, frame counts, mean Hz, ArUco coverage, and disk size."""
    base = Path(root_dir)
    manifest = load_dataset_manifest(base)
    episodes = list(manifest.get("episodes", []))
    by_qa: Dict[str, int] = {}
    by_state: Dict[str, int] = {}
    by_obj: Dict[str, int] = {}
    by_qc: Dict[str, int] = {}
    rates: List[float] = []
    aruco_eps = 0
    total_bytes = 0
    for f in base.rglob("*"):
        if f.is_file():
            total_bytes += f.stat().st_size

    for ep in episodes:
        qa = str(ep.get("qa_code", "UNKNOWN"))
        st = str(ep.get("local_state", "unknown"))
        obj = str(ep.get("object_label", "Bread"))
        qc = str(ep.get("data_quality_status", "GOLD"))
        by_qa[qa] = by_qa.get(qa, 0) + 1
        by_state[st] = by_state.get(st, 0) + 1
        by_obj[obj] = by_obj.get(obj, 0) + 1
        by_qc[qc] = by_qc.get(qc, 0) + 1
        if ep.get("aruco_tracked"):
            aruco_eps += 1
        dur = float(ep.get("duration_s", 0.0) or 0.0)
        nf = int(ep.get("n_frames", 0) or 0)
        if dur > 1e-3 and nf >= 2:
            rates.append((nf - 1) / dur)

    n_eps = len(episodes)
    return {
        "root_dir": str(base),
        "task": str(manifest.get("task", "wearable_bread_qa")),
        "finger_names": list(manifest.get("finger_names", [])),
        "n_taxels_per_finger": int(manifest.get("n_taxels_per_finger", 85)),
        "episode_count": n_eps,
        "total_frames": int(manifest.get("total_frames", 0)),
        "mean_sample_rate_hz": round(float(np.mean(rates)), 1) if rates else 0.0,
        "aruco_tracked_pct": round(100.0 * aruco_eps / max(1, n_eps), 1),
        "by_qa": by_qa,
        "by_state": by_state,
        "by_object": by_obj,
        "by_qc": by_qc,
        "size_mb": round(total_bytes / (1024.0 * 1024.0), 2),
    }
