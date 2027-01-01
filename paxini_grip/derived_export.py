"""Read-Only Derived `Index-Tip` + `Middle-Tip` Training View Exporter (WS-C Addendum).

Indonesian factory workers continue collecting full 4-finger recordings. There are zero
genuine Index/Middle-only bakery recordings in the dataset (HF rev ``f5e872b4``).

This module creates a strictly **read-only derived export** writing 2-finger
``[Index-Tip, Middle-Tip]`` views into a **separate output directory**, enforcing every
provenance, channel-selection, and immutability rule:

  1. **Select channels strictly by sensor NAME (``finger_names``), NEVER by array index
     or strongest-two peak force.**
     Verified HF rev ``f5e872b4`` layouts:
       - ``["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]`` -> ``[0, 1]``
       - ``["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"]``  -> ``[1, 2]``
         (prevents the ``[0, 1]`` == Thumb+Index corruption bug!)
       - ``["Index-Tip", "Middle-Tip", "Little-Tip"]``             -> ``[0, 1]``
       - ``["Thumb-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]`` -> REJECTED (no ``Index-Tip``)
  2. **Output order is ALWAYS ``["Index-Tip", "Middle-Tip"]``.**
  3. **Fail-closed skips (never fall back to strongest-two or ``[0, 1]``):**
       - Missing or empty ``finger_names`` -> skipped (``missing_finger_names``).
       - Recorder default ``("Ring-Tip", "Little-Tip")`` -> treated as unknown and skipped
         (``recorder_default_finger_names_unknown``).
       - ``len(finger_names) != channel_count`` -> skipped (``finger_names_channel_count_mismatch``).
       - Missing ``Index-Tip`` or ``Middle-Tip`` -> skipped (``missing_index_tip`` / ``missing_middle_tip``).
       - Duplicate target sensor names -> skipped (``duplicate_target_finger_name``).
  4. **Derived-only provenance & metadata:**
       - Copies ``physical_specimen_id`` and source SHA (``source_raw_tactile_sha256``, ``source_file_sha256``).
       - Sets ``derived_view="index_middle_pair"``, ``genuine_two_finger=False``,
         ``orientation_verified=False``, ``re_tared=False``, ``is_new_specimen=False``,
         ``source_provenance="derived"``.
       - Does NOT re-tare, does NOT resample, does NOT apply orientation transforms,
         and does NOT modify raw QC status.
  5. **Strict source immutability:**
       - Refuses any ``out_dir`` equal to or inside ``source_path``.
       - Computes source file SHA-256 BEFORE and AFTER export and asserts equality.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zipfile

import numpy as np

from .dataset_recorder import _atomic_savez_compressed, _atomic_write_text
from .episode_qc import SourceProvenance, compute_raw_tactile_sha256, normalize_source_provenance

DERIVED_EXPORT_SCHEMA = "paxini_derived_index_middle_export_v1"
DERIVED_VIEW_NAME = "index_middle_pair"
TARGET_FINGER_ORDER: Tuple[str, str] = ("Index-Tip", "Middle-Tip")
RECORDER_DEFAULT_FINGER_NAMES: Tuple[str, str] = ("Ring-Tip", "Little-Tip")


class DerivedExportError(ValueError):
    """Raised on unsafe export paths or violated source immutability."""


@dataclass(frozen=True)
class ChannelSelectionResult:
    """Result of strict name-based channel selection for ``[Index-Tip, Middle-Tip]``."""

    ok: bool
    indices: Optional[Tuple[int, int]]
    reason: str
    finger_names: Tuple[str, ...]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _assert_separate_output_dir(source_path: Path, out_dir: Path) -> None:
    src_res = Path(source_path).resolve()
    out_res = Path(out_dir).resolve()
    if src_res == out_res:
        raise DerivedExportError(
            f"Refusing in-place derived export: out_dir ({out_res}) equals source ({src_res})."
        )
    if src_res.is_dir() and out_res.is_relative_to(src_res):
        raise DerivedExportError(
            f"Refusing derived export inside source directory: out_dir ({out_res}) is under {src_res}."
        )


def select_index_middle_indices(
    finger_names: Optional[Sequence[str]],
    channel_count: int,
) -> ChannelSelectionResult:
    """Strictly resolve ``(index_tip_idx, middle_tip_idx)`` by exact sensor name.

    NEVER falls back to strongest-two or array indices ``[0, 1]``.
    Treats missing names and the recorder default ``("Ring-Tip", "Little-Tip")`` as unknown.
    """
    if not finger_names:
        return ChannelSelectionResult(False, None, "missing_finger_names", ())

    names = tuple(str(n).strip() for n in finger_names)
    if any(not n for n in names):
        return ChannelSelectionResult(False, None, "empty_finger_name_entry", names)

    if names == RECORDER_DEFAULT_FINGER_NAMES:
        return ChannelSelectionResult(
            False, None, "recorder_default_finger_names_unknown", names
        )

    if len(names) != int(channel_count):
        return ChannelSelectionResult(
            False,
            None,
            f"finger_names_channel_count_mismatch:{len(names)}!={int(channel_count)}",
            names,
        )

    idx_positions = [i for i, n in enumerate(names) if n == "Index-Tip"]
    mid_positions = [i for i, n in enumerate(names) if n == "Middle-Tip"]

    if len(idx_positions) > 1 or len(mid_positions) > 1:
        return ChannelSelectionResult(False, None, "duplicate_target_finger_name", names)

    if not idx_positions and not mid_positions:
        return ChannelSelectionResult(False, None, "missing_index_and_middle_tip", names)
    if not idx_positions:
        return ChannelSelectionResult(False, None, "missing_index_tip", names)
    if not mid_positions:
        return ChannelSelectionResult(False, None, "missing_middle_tip", names)

    return ChannelSelectionResult(
        True,
        (idx_positions[0], mid_positions[0]),
        "ok",
        names,
    )


def _extract_finger_names_from_meta(meta: Mapping[str, Any]) -> Optional[List[str]]:
    fnames = meta.get("finger_names")
    if isinstance(fnames, list) and fnames:
        return [str(x) for x in fnames]
    fcfg = meta.get("finger_configuration")
    if isinstance(fcfg, Mapping):
        cfnames = fcfg.get("finger_names")
        if isinstance(cfnames, list) and cfnames:
            return [str(x) for x in cfnames]
    return None


def _derive_single_episode_arrays(
    npz_bytes: bytes,
    meta: Mapping[str, Any],
    *,
    source_ref: str,
    source_file_sha256: str,
    out_dir: Path,
    export_id: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Derive one ``[Index-Tip, Middle-Tip]`` episode from raw NPZ bytes.

    Returns ``(exported_entry, skipped_entry)`` — exactly one is non-None.
    """
    ep_id = str(meta.get("episode_id") or Path(source_ref).stem)
    finger_names = _extract_finger_names_from_meta(meta)

    with np.load(io.BytesIO(npz_bytes)) as data:
        required_keys = ("timestamps_s", "tactile_taxels", "resultant_wrench")
        for rk in required_keys:
            if rk not in data.files:
                return None, {
                    "episode_id": ep_id,
                    "source_ref": source_ref,
                    "finger_names": finger_names,
                    "skip_reason": f"missing_npz_key:{rk}",
                }
        ts = np.array(data["timestamps_s"], copy=True)
        tax = np.array(data["tactile_taxels"], copy=True)
        wr = np.array(data["resultant_wrench"], copy=True)
        met = np.array(data["contact_metrics"], copy=True) if "contact_metrics" in data.files else None
        aruco = np.array(data["aruco_uv"], copy=True) if "aruco_uv" in data.files else None
        phase_labels = np.array(data["phase_labels"], copy=True) if "phase_labels" in data.files else None

    if tax.ndim != 4 or wr.ndim != 3 or tax.shape[0] != wr.shape[0] or tax.shape[1] != wr.shape[1]:
        return None, {
            "episode_id": ep_id,
            "source_ref": source_ref,
            "finger_names": finger_names,
            "skip_reason": f"invalid_tensor_shapes:tax={list(tax.shape)},wr={list(wr.shape)}",
        }

    channel_count = int(tax.shape[1])
    sel = select_index_middle_indices(finger_names, channel_count)
    if not sel.ok or sel.indices is None:
        return None, {
            "episode_id": ep_id,
            "source_ref": source_ref,
            "finger_names": list(sel.finger_names),
            "channel_count": channel_count,
            "skip_reason": sel.reason,
        }

    idx_i, mid_i = sel.indices
    ch_slice = [idx_i, mid_i]

    # Exact bit-for-bit channel slice: NO re-taring, NO resampling, NO orientation transform!
    out_tax = np.ascontiguousarray(tax[:, ch_slice, :, :])
    out_wr = np.ascontiguousarray(wr[:, ch_slice, :])
    arrays_to_save: Dict[str, np.ndarray] = {
        "timestamps_s": ts,
        "tactile_taxels": out_tax,
        "resultant_wrench": out_wr,
    }
    if met is not None and met.ndim == 3 and met.shape[1] == channel_count:
        arrays_to_save["contact_metrics"] = np.ascontiguousarray(met[:, ch_slice, :])
    if aruco is not None and aruco.ndim == 3 and aruco.shape[1] == channel_count:
        arrays_to_save["aruco_uv"] = np.ascontiguousarray(aruco[:, ch_slice, :])
    if phase_labels is not None:
        arrays_to_save["phase_labels"] = phase_labels

    # Preserve source raw SHA-256 and physical_specimen_id
    source_raw_sha = str(
        meta.get("raw_tactile_sha256")
        or meta.get("content_sha256")
        or compute_raw_tactile_sha256(tax, wr)
    )
    derived_tactile_sha = compute_raw_tactile_sha256(out_tax, out_wr)
    raw_phys = (
        meta.get("physical_specimen_id")
        or meta.get("specimen_id")
        or meta.get("sample_id")
    )
    phys_spec_id: Optional[str] = (
        str(raw_phys).strip() if raw_phys not in (None, "") else None
    )
    orig_prov = (
        normalize_source_provenance(meta.get("original_source_provenance"))
        or normalize_source_provenance(meta.get("source_provenance"))
        or SourceProvenance.ORIGINAL_PHYSICAL.value
    )
    if orig_prov == SourceProvenance.DERIVED.value:
        orig_prov = normalize_source_provenance(meta.get("original_source_provenance")) or SourceProvenance.DERIVED.value

    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    npz_rel = f"episodes/{export_id}.npz"
    meta_rel = f"episodes/{export_id}_meta.json"
    _atomic_savez_compressed(out_dir / npz_rel, **arrays_to_save)

    exported_meta: Dict[str, Any] = {
        "schema": DERIVED_EXPORT_SCHEMA,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "episode_id": export_id,
        "source_episode_id": ep_id,
        "source_ref": source_ref,
        # Required derived-view flags (NEVER a new physical specimen!)
        "derived_view": DERIVED_VIEW_NAME,
        "genuine_two_finger": False,
        "is_new_specimen": False,
        "orientation_verified": False,
        "re_tared": False,
        # Provenance & identity preservation
        "physical_specimen_id": phys_spec_id,
        "source_specimen_id": phys_spec_id,
        "source_provenance": SourceProvenance.DERIVED.value,
        "original_source_provenance": orig_prov,
        "source_raw_tactile_sha256": source_raw_sha,
        "source_file_sha256": source_file_sha256,
        "derived_tactile_sha256": derived_tactile_sha,
        # Channel provenance (strictly Index-Tip then Middle-Tip)
        "finger_names": list(TARGET_FINGER_ORDER),
        "source_finger_names": list(sel.finger_names),
        "selected_channel_indices": [int(idx_i), int(mid_i)],
        "n_taxels_per_finger": int(out_tax.shape[2]),
        "n_frames": int(out_tax.shape[0]),
        "npz_file": npz_rel,
        "meta_file": meta_rel,
        # Preserve original sampling & QC untouched
        "sampling_timestamps": meta.get("sampling_timestamps"),
        "sample_rate_hz": meta.get("sample_rate_hz"),
        "duration_s": meta.get("duration_s"),
        "data_quality_status": meta.get("data_quality_status"),
        "ground_truth_label": meta.get("ground_truth_label"),
        "ground_truth_source": meta.get("ground_truth_source"),
        "object_label": meta.get("object_label"),
        "product_identity": meta.get("product_identity"),
        "verified_condition": meta.get("verified_condition"),
        "batch_id": meta.get("batch_id"),
        "production_batch_id": meta.get("production_batch_id") or meta.get("batch_id"),
        "bakery_id": meta.get("bakery_id"),
        "pack_id": meta.get("pack_id"),
        "loaf_id": meta.get("loaf_id"),
        "storage_duration_hours": meta.get("storage_duration_hours", meta.get("age_hours")),
        "pinch_index": meta.get("pinch_index", meta.get("touch_index")),
        "split_tag": meta.get("split_tag"),
        "calibration_id": meta.get("calibration_id") or meta.get("calibration_version"),
        "operator_id": meta.get("operator_id"),
        "device_id": meta.get("device_id"),
    }
    _atomic_write_text(out_dir / meta_rel, json.dumps(exported_meta, indent=2, default=str))
    return exported_meta, None


def export_index_middle_pair_from_dir(
    source_dir: Path | str,
    out_dir: Path | str,
) -> Dict[str, Any]:
    """Read-only derived export of ``[Index-Tip, Middle-Tip]`` views from a recorded dataset directory."""
    src = Path(source_dir)
    dst = Path(out_dir)
    _assert_separate_output_dir(src, dst)
    if not src.exists() or not src.is_dir():
        raise DerivedExportError(f"Source directory does not exist: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    meta_files = sorted(
        p for p in src.rglob("*_meta.json")
        if p.is_file() and p.name != "shift_meta.json"
    )

    exported: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    verified_source_hashes: Dict[str, str] = {}

    for idx, mp in enumerate(meta_files, start=1):
        npzp = mp.with_name(mp.name[:-len("_meta.json")] + ".npz")
        if not npzp.exists():
            skipped.append(
                {
                    "episode_id": mp.stem,
                    "source_ref": str(mp.relative_to(src)),
                    "skip_reason": "missing_npz_file",
                }
            )
            continue

        # Snapshot source SHA-256 BEFORE reading/exporting
        npz_sha_before = _sha256_file(npzp)
        meta_sha_before = _sha256_file(mp)
        raw_meta = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict):
            skipped.append(
                {
                    "episode_id": mp.stem,
                    "source_ref": str(mp.relative_to(src)),
                    "skip_reason": "invalid_meta_json",
                }
            )
            continue

        npz_bytes = npzp.read_bytes()
        exp_id = f"im_{idx:05d}_{str(raw_meta.get('episode_id') or npzp.stem)}"
        exp_entry, skip_entry = _derive_single_episode_arrays(
            npz_bytes,
            raw_meta,
            source_ref=str(npzp.relative_to(src)),
            source_file_sha256=npz_sha_before,
            out_dir=dst,
            export_id=exp_id,
        )

        # HARD IMMUTABILITY ASSERTION: source files MUST be bit-for-bit unchanged after export
        npz_sha_after = _sha256_file(npzp)
        meta_sha_after = _sha256_file(mp)
        if npz_sha_after != npz_sha_before or meta_sha_after != meta_sha_before:
            raise DerivedExportError(
                f"Source immutability violation detected on {npzp} / {mp}!"
            )
        verified_source_hashes[str(npzp.relative_to(src))] = npz_sha_after

        if exp_entry is not None:
            exported.append(exp_entry)
        elif skip_entry is not None:
            skipped.append(skip_entry)

    manifest = {
        "schema": DERIVED_EXPORT_SCHEMA,
        "derived_view": DERIVED_VIEW_NAME,
        "genuine_two_finger": False,
        "orientation_verified": False,
        "re_tared": False,
        "source_provenance": SourceProvenance.DERIVED.value,
        "finger_names": list(TARGET_FINGER_ORDER),
        "source_dir": str(src.resolve()),
        "out_dir": str(dst.resolve()),
        "exported_count": len(exported),
        "skipped_count": len(skipped),
        "source_immutability_verified": True,
        "verified_source_file_count": len(verified_source_hashes),
        "exported": exported,
        "skipped": skipped,
    }
    _atomic_write_text(dst / "export_manifest.json", json.dumps(manifest, indent=2, default=str))
    return manifest


def export_index_middle_pair_from_zip(
    zip_path: Path | str,
    out_dir: Path | str,
) -> Dict[str, Any]:
    """Read-only derived export directly from a compressed shift `.zip` archive (zero extraction)."""
    zp = Path(zip_path)
    dst = Path(out_dir)
    _assert_separate_output_dir(zp, dst)
    if not zp.exists() or not zp.is_file():
        raise DerivedExportError(f"Source zip does not exist: {zp}")

    dst.mkdir(parents=True, exist_ok=True)
    zip_sha_before = _sha256_file(zp)

    exported: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    seen_source_shas: set[str] = set()

    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        meta_members = sorted(
            n for n in names
            if n.endswith("_meta.json") and not n.endswith("shift_meta.json")
        )
        for idx, mp in enumerate(meta_members, start=1):
            npzp = mp[:-len("_meta.json")] + ".npz"
            if npzp not in names:
                skipped.append(
                    {
                        "episode_id": Path(mp).stem,
                        "source_ref": f"{zp.name}::{mp}",
                        "skip_reason": "missing_npz_file",
                    }
                )
                continue
            try:
                raw_meta = json.loads(zf.read(mp).decode("utf-8"))
            except Exception:
                skipped.append(
                    {
                        "episode_id": Path(mp).stem,
                        "source_ref": f"{zp.name}::{mp}",
                        "skip_reason": "invalid_meta_json",
                    }
                )
                continue
            if not isinstance(raw_meta, dict):
                skipped.append(
                    {
                        "episode_id": Path(mp).stem,
                        "source_ref": f"{zp.name}::{mp}",
                        "skip_reason": "non_dict_meta_json",
                    }
                )
                continue

            npz_bytes = zf.read(npzp)
            npz_sha = _sha256_bytes(npz_bytes)
            dedup_key = str(raw_meta.get("raw_tactile_sha256") or raw_meta.get("content_sha256") or npz_sha)
            if dedup_key in seen_source_shas:
                skipped.append(
                    {
                        "episode_id": str(raw_meta.get("episode_id") or Path(npzp).stem),
                        "source_ref": f"{zp.name}::{npzp}",
                        "skip_reason": "duplicate_raw_tactile_sha256",
                    }
                )
                continue
            seen_source_shas.add(dedup_key)

            exp_id = f"im_{idx:05d}_{str(raw_meta.get('episode_id') or Path(npzp).stem)}"
            exp_entry, skip_entry = _derive_single_episode_arrays(
                npz_bytes,
                raw_meta,
                source_ref=f"{zp.name}::{npzp}",
                source_file_sha256=npz_sha,
                out_dir=dst,
                export_id=exp_id,
            )
            if exp_entry is not None:
                exported.append(exp_entry)
            elif skip_entry is not None:
                skipped.append(skip_entry)

    # HARD IMMUTABILITY ASSERTION: source zip SHA-256 unchanged after export
    zip_sha_after = _sha256_file(zp)
    if zip_sha_after != zip_sha_before:
        raise DerivedExportError(f"Source zip immutability violation detected on {zp}!")

    manifest = {
        "schema": DERIVED_EXPORT_SCHEMA,
        "derived_view": DERIVED_VIEW_NAME,
        "genuine_two_finger": False,
        "orientation_verified": False,
        "re_tared": False,
        "source_provenance": SourceProvenance.DERIVED.value,
        "finger_names": list(TARGET_FINGER_ORDER),
        "source_zip": str(zp.resolve()),
        "source_zip_sha256": zip_sha_after,
        "out_dir": str(dst.resolve()),
        "exported_count": len(exported),
        "skipped_count": len(skipped),
        "source_immutability_verified": True,
        "exported": exported,
        "skipped": skipped,
    }
    _atomic_write_text(dst / "export_manifest.json", json.dumps(manifest, indent=2, default=str))
    return manifest


__all__ = [
    "ChannelSelectionResult",
    "DERIVED_EXPORT_SCHEMA",
    "DERIVED_VIEW_NAME",
    "DerivedExportError",
    "RECORDER_DEFAULT_FINGER_NAMES",
    "TARGET_FINGER_ORDER",
    "export_index_middle_pair_from_dir",
    "export_index_middle_pair_from_zip",
    "select_index_middle_indices",
]
