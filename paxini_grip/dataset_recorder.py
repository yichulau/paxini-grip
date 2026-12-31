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
from uuid import uuid4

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
    SourceProvenance,
    build_episode_record,
    compute_raw_tactile_sha256,
    evaluate_episode_qc,
    normalize_legacy_episode_meta,
    normalize_source_provenance,
    pseudonymize_identifier,
    resolve_origin_for_label_correction,
    resolve_provenance_fields,
    segment_six_phases,
    validate_source_provenance,
)

DEFAULT_DATASET_DIR = Path("data/datasets/wearable_qa")
CORRECTIONS_FILENAME = "corrections.jsonl"
CORRECTION_AUDIT_SCHEMA = "paxini_correction_audit_v1"
VALID_CORRECTION_ACTIONS: Tuple[str, ...] = ("undo", "correct_label", "invalidate")


def _append_jsonl_durable(path: Path, record: Dict[str, Any]) -> None:
    """Append one JSON record to a JSONL audit log with flush + fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def load_correction_audit(root_dir: Path) -> List[Dict[str, Any]]:
    """Load all append-only correction/undo/invalidation audit records from `corrections.jsonl`."""
    cpath = Path(root_dir) / CORRECTIONS_FILENAME
    if not cpath.exists():
        return []
    records: List[Dict[str, Any]] = []
    with cpath.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
    return records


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
        task: Optional[str] = None,
        finger_names: Optional[Sequence[str]] = None,
        n_taxels: Optional[int] = None,
        device_id: str = "",
        session_id: str = "",
        calibration_version: str = "cal_v1",
        software_version: str = "0.1.0",
        model_version: str = "none",
        pseudonymize_ids: bool = False,
        qc_config: Optional[QCConfig] = None,
        source_provenance: str | SourceProvenance = SourceProvenance.ORIGINAL_PHYSICAL,
        replay_mode: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.episodes_dir = self.root_dir / "episodes"
        self.manifest_path = self.root_dir / "manifest.json"
        self._explicit_task = task is not None
        self._explicit_finger_names = finger_names is not None
        self._explicit_n_taxels = n_taxels is not None
        self.task = "wearable_bread_qa" if task is None else task
        self.finger_names = list(("Ring-Tip", "Little-Tip") if finger_names is None else finger_names)
        self.n_taxels = 85 if n_taxels is None else int(n_taxels)
        self.device_id = str(device_id or "dev_local")
        self.session_id = str(session_id or f"sess_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
        self.calibration_version = str(calibration_version)
        self.software_version = str(software_version)
        self.model_version = str(model_version)
        self.pseudonymize_ids = bool(pseudonymize_ids)
        self.qc_config = qc_config or QCConfig()
        self.replay_mode = bool(replay_mode)
        if self.replay_mode:
            self.source_provenance = SourceProvenance.RECORDED_REPLAY.value
        else:
            self.source_provenance = validate_source_provenance(source_provenance)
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
            if not isinstance(raw, dict):
                return
            if not self._explicit_task:
                m_task = raw.get("task")
                if isinstance(m_task, str) and m_task.strip():
                    self.task = m_task
            if not self._explicit_finger_names:
                m_fingers = raw.get("finger_names")
                if (
                    isinstance(m_fingers, list)
                    and m_fingers
                    and all(isinstance(f, str) and f.strip() for f in m_fingers)
                ):
                    self.finger_names = list(m_fingers)
            if not self._explicit_n_taxels:
                m_taxels = raw.get("n_taxels_per_finger")
                if isinstance(m_taxels, int) and not isinstance(m_taxels, bool) and m_taxels > 0:
                    self.n_taxels = int(m_taxels)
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
        if gt_src_raw is None:
            gt_src_raw = meta_in.get("label_provenance")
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
        qc_wrench_seq: Optional[Sequence[Sequence[Tuple[float, float, float]]]] = None,
        calibration_valid: bool = True,
        sensor_comm_ok: bool = True,
        sensor_faults: Sequence[str] = (),
        camera_enabled: bool = False,
        source_provenance: Optional[str | SourceProvenance] = None,
        original_source_provenance: Optional[str | SourceProvenance] = None,
        source_specimen_id: Optional[str] = None,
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

        qc_wrench_arr = (
            np.asarray(qc_wrench_seq, dtype=np.float32)
            if qc_wrench_seq is not None and len(qc_wrench_seq) == t_len
            else None
        )
        seg = segment_six_phases(ts_rel, qc_wrench_arr if qc_wrench_arr is not None else wrench_arr)
        content_sha = compute_raw_tactile_sha256(tax_arr, wrench_arr)

        resolved_qc: Optional[QCResult] = qc_result
        if resolved_qc is None and run_qc:
            resolved_qc = evaluate_episode_qc(
                timestamps_s=ts_rel,
                taxels_seq=tax_arr,
                wrench_seq=wrench_arr,
                metrics_seq=metrics_arr,
                qc_wrench_seq=qc_wrench_arr,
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

        # Immutable source provenance resolution: replay mode ALWAYS stamps recorded_replay
        is_replay_flag = bool(self.replay_mode or meta_in.get("is_replay", False))
        if is_replay_flag:
            eff_src_prov: str | SourceProvenance = SourceProvenance.RECORDED_REPLAY.value
            eff_orig_prov: Optional[str | SourceProvenance] = SourceProvenance.RECORDED_REPLAY.value
        else:
            raw_prov = (
                source_provenance
                if source_provenance is not None
                else meta_in.get("source_provenance", self.source_provenance)
            )
            raw_orig_prov = (
                original_source_provenance
                if original_source_provenance is not None
                else meta_in.get("original_source_provenance")
            )
            eff_src_prov = raw_prov if raw_prov not in (None, "") else self.source_provenance
            eff_orig_prov = raw_orig_prov if raw_orig_prov not in (None, "") else None

        eff_src_spec = (
            source_specimen_id
            if source_specimen_id not in (None, "")
            else (
                str(meta_in.get("source_specimen_id")).strip()
                if meta_in.get("source_specimen_id") not in (None, "")
                else None
            )
        )
        resolved_src_prov, resolved_orig_prov, resolved_src_spec = resolve_provenance_fields(
            source_provenance=eff_src_prov,
            original_source_provenance=eff_orig_prov,
            source_specimen_id=eff_src_spec,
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
            source_provenance=resolved_src_prov,
            original_source_provenance=resolved_orig_prov,
            source_specimen_id=resolved_src_spec,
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
            "raw_tactile_sha256": content_sha,
            "active_contact_tactile_sha256": str(clean_meta.get("active_contact_tactile_sha256") or ""),
            "source_provenance": clean_meta["source_provenance"],
            "original_source_provenance": clean_meta["original_source_provenance"],
            "synchronisation_status": clean_meta["synchronisation_status"]["state"],
        }
        if clean_meta.get("source_specimen_id"):
            index_entry["source_specimen_id"] = clean_meta["source_specimen_id"]
        for opt_key in (
            "sample_id",
            "physical_specimen_id",
            "specimen_id",
            "batch_id",
            "product_id",
            "product_identity",
            "verified_condition",
            "ground_truth_label",
            "label_provenance",
            "device_id",
            "site_id",
            "session_id",
            "exploration_id",
            "step_index",
            "region",
            "action_type",
            "operator_id",
            "trust_tier",
            "excluded_from_training",
            "ground_truth_status",
        ):
            if opt_key in clean_meta and clean_meta[opt_key] not in (None, ""):
                index_entry[opt_key] = clean_meta[opt_key]
        self._episodes_index.append(index_entry)
        self._write_manifest()
        return clean_meta

    @property
    def corrections_path(self) -> Path:
        return self.root_dir / CORRECTIONS_FILENAME

    def mark_episode(self, episode_id: str, **fields: object) -> Dict[str, object]:
        """Annotate a saved episode (e.g. ``ground_truth_status="undone"``) in its meta file and the manifest.

        Tensors are never deleted, so an undo or label correction stays reversible and auditable.
        Fails closed on missing/corrupt/unwritable ``_meta.json`` and uses atomic disk writes.
        """
        entry = next((e for e in self._episodes_index if e.get("episode_id") == episode_id), None)
        if entry is None:
            raise KeyError(f"Unknown episode {episode_id!r} in {self.manifest_path}")
        meta_rel = str(entry.get("meta_file", f"episodes/{episode_id}_meta.json"))
        meta_path = self.root_dir / meta_rel
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Cannot update episode {episode_id!r}: metadata file missing at {meta_path}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Episode metadata at {meta_path} is not a JSON object")
        meta.update(fields)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, default=str))
        entry.update(fields)
        self._write_manifest()
        return dict(entry)

    def _append_correction_record(
        self,
        *,
        episode_id: str,
        content_sha256: str,
        action: str,
        old_label: Optional[str],
        new_label: Optional[str],
        actor: str,
        supervisor_id: str = "",
        reason: str = "",
        raw_tactile_sha256: str = "",
        source_provenance: Optional[str] = None,
        original_source_provenance: Optional[str] = None,
        physical_specimen_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        act = str(action).strip().lower()
        if act not in VALID_CORRECTION_ACTIONS:
            raise ValueError(
                f"Invalid correction action {action!r}; expected one of {VALID_CORRECTION_ACTIONS}"
            )
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="milliseconds")
        eff_raw_sha = str(raw_tactile_sha256 or content_sha256 or "")
        rec: Dict[str, Any] = {
            "schema": CORRECTION_AUDIT_SCHEMA,
            "correction_id": f"corr_{now_dt.strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}",
            "episode_id": str(episode_id),
            "content_sha256": str(content_sha256 or eff_raw_sha),
            "raw_tactile_sha256": eff_raw_sha,
            "action": act,
            "old_label": old_label,
            "new_label": new_label,
            "actor": str(actor or supervisor_id or "unknown"),
            "supervisor_id": str(supervisor_id or actor or ""),
            "reason": str(reason or ""),
            "timestamp_utc": now_iso,
        }
        if source_provenance:
            rec["source_provenance"] = str(source_provenance)
        if original_source_provenance:
            rec["original_source_provenance"] = str(original_source_provenance)
        if physical_specimen_id:
            rec["physical_specimen_id"] = str(physical_specimen_id)
        _append_jsonl_durable(self.corrections_path, rec)
        return rec

    def _read_episode_meta_strict(self, episode_id: str) -> Tuple[Dict[str, object], Path, Dict[str, Any]]:
        entry = next((e for e in self._episodes_index if e.get("episode_id") == episode_id), None)
        if entry is None:
            raise KeyError(f"Unknown episode {episode_id!r} in {self.manifest_path}")
        meta_rel = str(entry.get("meta_file", f"episodes/{episode_id}_meta.json"))
        meta_path = self.root_dir / meta_rel
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Cannot update episode {episode_id!r}: metadata file missing at {meta_path}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Episode metadata at {meta_path} is not a JSON object")
        return entry, meta_path, meta

    def _extract_provenance_for_audit(
        self,
        episode_id: str,
        entry: Dict[str, object],
        meta: Dict[str, Any],
    ) -> Tuple[str, Optional[str], Optional[str], str]:
        """Extract ``(raw_sha, source_provenance, original_source_provenance, physical_specimen_id)`` fail-closed."""
        raw_sha = str(
            meta.get("raw_tactile_sha256")
            or meta.get("content_sha256")
            or (meta.get("raw_tactile_measurements") or {}).get("raw_tactile_sha256")
            or (meta.get("raw_tactile_measurements") or {}).get("content_sha256")
            or entry.get("raw_tactile_sha256")
            or entry.get("content_sha256")
            or ""
        )
        src_prov = normalize_source_provenance(
            meta.get("source_provenance") or entry.get("source_provenance")
        )
        raw_orig_prov = normalize_source_provenance(
            meta.get("original_source_provenance") or entry.get("original_source_provenance")
        )
        orig_prov = resolve_origin_for_label_correction(src_prov, raw_orig_prov)
        phys_spec = str(
            meta.get("physical_specimen_id")
            or entry.get("physical_specimen_id")
            or meta.get("sample_id")
            or entry.get("sample_id")
            or episode_id
        ).strip()
        return raw_sha, src_prov, orig_prov, phys_spec

    def undo_episode(
        self,
        episode_id: str,
        *,
        actor: str = "worker",
        reason: str = "worker_undo",
    ) -> Dict[str, Any]:
        """Fail-closed atomic undo of a saved episode with append-only `corrections.jsonl` audit."""
        entry, meta_path, meta = self._read_episode_meta_strict(episode_id)
        old_label = meta.get("ground_truth_label") or meta.get("object_label")
        old_label_str = str(old_label) if old_label not in (None, "") else None
        content_sha, src_prov, orig_prov, phys_spec = self._extract_provenance_for_audit(episode_id, entry, meta)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        updates: Dict[str, Any] = {
            "ground_truth_status": "undone",
            "excluded_from_training": True,
            "trust_tier": "UNVERIFIED",
            "undone_at_utc": now_iso,
            "undo_reason": str(reason or "worker_undo"),
            "undone_by": str(actor or "worker"),
        }
        meta.update(updates)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, default=str))
        entry.update(updates)
        self._write_manifest()
        audit = self._append_correction_record(
            episode_id=episode_id,
            content_sha256=content_sha,
            raw_tactile_sha256=content_sha,
            source_provenance=src_prov,
            original_source_provenance=orig_prov,
            physical_specimen_id=phys_spec,
            action="undo",
            old_label=old_label_str,
            new_label=None,
            actor=str(actor or "worker"),
            supervisor_id="",
            reason=str(reason or "worker_undo"),
        )
        return {"episode": dict(entry), "audit": audit}

    def invalidate_episode(
        self,
        episode_id: str,
        *,
        supervisor_id: str,
        reason: str = "supervisor_invalidated",
        actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fail-closed atomic invalidation of a saved episode with append-only `corrections.jsonl` audit."""
        sup = str(supervisor_id or "").strip()
        if not sup:
            raise ValueError("supervisor_id is required to invalidate an episode")
        entry, meta_path, meta = self._read_episode_meta_strict(episode_id)
        old_label = meta.get("ground_truth_label") or meta.get("object_label")
        old_label_str = str(old_label) if old_label not in (None, "") else None
        content_sha, src_prov, orig_prov, phys_spec = self._extract_provenance_for_audit(episode_id, entry, meta)
        now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        updates: Dict[str, Any] = {
            "ground_truth_status": "invalidated",
            "excluded_from_training": True,
            "trust_tier": "UNVERIFIED",
            "invalidated_at_utc": now_iso,
            "invalidation_reason": str(reason or "supervisor_invalidated"),
            "invalidated_by": sup,
        }
        meta.update(updates)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, default=str))
        entry.update(updates)
        self._write_manifest()
        audit = self._append_correction_record(
            episode_id=episode_id,
            content_sha256=content_sha,
            raw_tactile_sha256=content_sha,
            source_provenance=src_prov,
            original_source_provenance=orig_prov,
            physical_specimen_id=phys_spec,
            action="invalidate",
            old_label=old_label_str,
            new_label=None,
            actor=str(actor or sup),
            supervisor_id=sup,
            reason=str(reason or "supervisor_invalidated"),
        )
        return {"episode": dict(entry), "audit": audit}

    def correct_episode_label(
        self,
        episode_id: str,
        new_label: str,
        *,
        supervisor_id: str,
        reason: str = "",
        actor: Optional[str] = None,
        ground_truth_source: str = "human_corrected",
        update_object_label: bool = True,
    ) -> Dict[str, Any]:
        """Fail-closed atomic supervisor label correction with append-only `corrections.jsonl` audit.

        Raw tactile `.npz` tensors are NEVER deleted; full correction history is preserved.
        """
        sup = str(supervisor_id or "").strip()
        if not sup:
            raise ValueError("supervisor_id is required for an auditable label correction")
        clean_new = str(new_label or "").strip()
        if not clean_new or clean_new.lower() in ("none", "unlabelled", "unlabeled"):
            raise ValueError(f"new_label must be a non-empty valid label, got {new_label!r}")
        gt_src = str(ground_truth_source or "human_corrected").strip().lower()
        if gt_src in FORBIDDEN_GT_SOURCES:
            raise ValueError(
                f"Forbidden ground_truth_source={gt_src!r}: model predictions must NEVER be used as ground truth."
            )

        entry, meta_path, meta = self._read_episode_meta_strict(episode_id)
        old_label = meta.get("ground_truth_label") or meta.get("object_label")
        old_label_str = str(old_label) if old_label not in (None, "") else None
        content_sha, _src_prov, orig_prov, orig_spec_id = self._extract_provenance_for_audit(episode_id, entry, meta)
        orig_src_spec = str(
            meta.get("source_specimen_id")
            or entry.get("source_specimen_id")
            or orig_spec_id
        ).strip()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

        history = list(meta.get("correction_history") or [])
        history.append(
            {
                "action": "correct_label",
                "old_label": old_label_str,
                "new_label": clean_new,
                "actor": str(actor or sup),
                "supervisor_id": sup,
                "reason": str(reason or ""),
                "timestamp_utc": now_iso,
            }
        )

        meta_updates: Dict[str, Any] = {
            "ground_truth_label": clean_new,
            "ground_truth_source": gt_src,
            "ground_truth_status": "corrected",
            "source_provenance": SourceProvenance.CORRECTED_LABEL.value,
            "original_source_provenance": orig_prov,
            "raw_tactile_sha256": content_sha,
            "physical_specimen_id": orig_spec_id,
            "source_specimen_id": orig_src_spec,
            "was_correction": True,
            "excluded_from_training": False,
            "trust_tier": "GOLD",
            "previous_label": old_label_str,
            "corrected_by": sup,
            "correction_reason": str(reason or ""),
            "corrected_at_utc": now_iso,
            "correction_history": history,
        }
        if update_object_label:
            meta_updates["object_label"] = clean_new
        if "verified_condition" in meta:
            meta_updates["verified_condition"] = clean_new

        qc_obj = meta.get("data_quality_status")
        if isinstance(qc_obj, dict):
            qc_st = str(qc_obj.get("status", "")).strip().upper()
            if qc_st in ("UNLABELLED", "SILVER"):
                qc_copy = dict(qc_obj)
                qc_copy["status"] = QC_STATUS_GOLD
                qc_copy["training_eligible"] = True
                meta_updates["data_quality_status"] = qc_copy

        meta.update(meta_updates)
        _atomic_write_text(meta_path, json.dumps(meta, indent=2, default=str))

        manifest_updates: Dict[str, Any] = {
            "ground_truth_label": clean_new,
            "ground_truth_source": gt_src,
            "ground_truth_status": "corrected",
            "source_provenance": SourceProvenance.CORRECTED_LABEL.value,
            "original_source_provenance": orig_prov,
            "raw_tactile_sha256": content_sha,
            "physical_specimen_id": orig_spec_id,
            "source_specimen_id": orig_src_spec,
            "was_correction": True,
            "excluded_from_training": False,
            "trust_tier": "GOLD",
            "corrected_by": sup,
            "corrected_at_utc": now_iso,
        }
        if update_object_label:
            manifest_updates["object_label"] = clean_new
        if "verified_condition" in entry:
            manifest_updates["verified_condition"] = clean_new
        if isinstance(meta.get("data_quality_status"), dict):
            manifest_updates["data_quality_status"] = str(meta["data_quality_status"].get("status", QC_STATUS_GOLD))

        entry.update(manifest_updates)
        self._write_manifest()

        audit = self._append_correction_record(
            episode_id=episode_id,
            content_sha256=content_sha,
            raw_tactile_sha256=content_sha,
            source_provenance=SourceProvenance.CORRECTED_LABEL.value,
            original_source_provenance=orig_prov,
            physical_specimen_id=orig_spec_id,
            action="correct_label",
            old_label=old_label_str,
            new_label=clean_new,
            actor=str(actor or sup),
            supervisor_id=sup,
            reason=str(reason or ""),
        )
        return {"episode": dict(entry), "audit": audit}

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


def _mark_sync_queue_dirty_if_configured(
    *,
    dataset_dir: Path,
    sync_queue_path: Optional[Path] = None,
    shift_id: Optional[str] = None,
    shift_dir: Optional[Path] = None,
) -> bool:
    if sync_queue_path is None:
        return False
    from .worker_mode import PendingSyncQueue

    q_dir = Path(shift_dir) if shift_dir is not None else Path(dataset_dir)
    q_shift = str(shift_id or q_dir.name)
    queue = PendingSyncQueue(Path(sync_queue_path))
    queue.mark_dirty(q_shift, q_dir)
    return True


def correct_episode_label(
    dataset_dir: Path | str,
    episode_id: str,
    new_label: str,
    *,
    supervisor_id: str,
    reason: str = "",
    actor: Optional[str] = None,
    ground_truth_source: str = "human_corrected",
    update_object_label: bool = True,
    sync_queue_path: Optional[Path | str] = None,
    shift_id: Optional[str] = None,
    shift_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Supervisor label correction API: updates `_meta.json` + `manifest.json` + `corrections.jsonl` atomically."""
    ds_dir = Path(dataset_dir)
    if not (ds_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Dataset manifest not found in {ds_dir}")
    rec = VisuoTactileDatasetRecorder(ds_dir)
    res = rec.correct_episode_label(
        episode_id,
        new_label,
        supervisor_id=supervisor_id,
        reason=reason,
        actor=actor,
        ground_truth_source=ground_truth_source,
        update_object_label=update_object_label,
    )
    dirty = _mark_sync_queue_dirty_if_configured(
        dataset_dir=ds_dir,
        sync_queue_path=Path(sync_queue_path) if sync_queue_path is not None else None,
        shift_id=shift_id,
        shift_dir=Path(shift_dir) if shift_dir is not None else None,
    )
    res["requeued_for_sync"] = dirty
    return res


def undo_recorded_episode(
    dataset_dir: Path | str,
    episode_id: str,
    *,
    actor: str = "worker",
    reason: str = "worker_undo",
    sync_queue_path: Optional[Path | str] = None,
    shift_id: Optional[str] = None,
    shift_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Undo a recorded episode atomically and append to `corrections.jsonl` (optionally dirtying sync queue)."""
    ds_dir = Path(dataset_dir)
    if not (ds_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Dataset manifest not found in {ds_dir}")
    rec = VisuoTactileDatasetRecorder(ds_dir)
    res = rec.undo_episode(episode_id, actor=actor, reason=reason)
    dirty = _mark_sync_queue_dirty_if_configured(
        dataset_dir=ds_dir,
        sync_queue_path=Path(sync_queue_path) if sync_queue_path is not None else None,
        shift_id=shift_id,
        shift_dir=Path(shift_dir) if shift_dir is not None else None,
    )
    res["requeued_for_sync"] = dirty
    return res


def invalidate_recorded_episode(
    dataset_dir: Path | str,
    episode_id: str,
    *,
    supervisor_id: str,
    reason: str = "supervisor_invalidated",
    actor: Optional[str] = None,
    sync_queue_path: Optional[Path | str] = None,
    shift_id: Optional[str] = None,
    shift_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Invalidate a recorded episode atomically and append to `corrections.jsonl` (optionally dirtying sync queue)."""
    ds_dir = Path(dataset_dir)
    if not (ds_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Dataset manifest not found in {ds_dir}")
    rec = VisuoTactileDatasetRecorder(ds_dir)
    res = rec.invalidate_episode(episode_id, supervisor_id=supervisor_id, reason=reason, actor=actor)
    dirty = _mark_sync_queue_dirty_if_configured(
        dataset_dir=ds_dir,
        sync_queue_path=Path(sync_queue_path) if sync_queue_path is not None else None,
        shift_id=shift_id,
        shift_dir=Path(shift_dir) if shift_dir is not None else None,
    )
    res["requeued_for_sync"] = dirty
    return res
