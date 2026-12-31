"""Incremental Collection-Wave Tracker against frozen Gen 5 baseline.

Tracks marginal accuracy, Macro-F1, and ECE gain per collection wave (`Wave 0` baseline,
`Wave 1`, `Wave 2`, ...) on a strictly independent validation set (never overlapping wave
training specimens and never touching `final_holdout`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .fingerprint import EpisodeRecord
from .metrics import (
    ALL_FINGER_VIEWS,
    FINGER_VIEW_4F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
)
from .splits import FINAL_HOLDOUT_SPLIT_NAME, SPLIT_STATUS_PROVISIONAL, VALID_SPLIT_STATUSES

WAVE_TRACKER_SCHEMA = "paxini_collection_wave_tracker_v1"


def _view_scalar(eval_report: Mapping[str, Any], view: str, task_key: str, metric_key: str) -> Optional[float]:
    v = (eval_report.get("finger_views") or {}).get(view)
    if not isinstance(v, Mapping) or not v.get("available"):
        return None
    task = v.get(task_key)
    if not isinstance(task, Mapping):
        return None
    val = task.get(metric_key)
    return float(val) if isinstance(val, (int, float)) else None


def _extract_wave_summary_scalars(eval_report: Mapping[str, Any]) -> Dict[str, Dict[str, Optional[float]]]:
    """Pull key scalar metrics per finger view for clean delta computation."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for view in ALL_FINGER_VIEWS:
        out[view] = {
            "joint_6class_acc": _view_scalar(eval_report, view, "joint_6class", "accuracy"),
            "joint_6class_macro_f1": _view_scalar(eval_report, view, "joint_6class", "macro_f1"),
            "joint_6class_ece": _view_scalar(eval_report, view, "joint_6class", "ece"),
            "joint_6class_nll": _view_scalar(eval_report, view, "joint_6class", "nll"),
            "joint_6class_brier": _view_scalar(eval_report, view, "joint_6class", "brier_score"),
            "blind_3sku_acc": _view_scalar(eval_report, view, "blind_3sku", "accuracy"),
            "blind_freshness_acc": _view_scalar(eval_report, view, "blind_freshness", "accuracy"),
            "known_sku_freshness_acc": _view_scalar(eval_report, view, "known_sku_freshness", "accuracy"),
        }
    return out


def _compute_deltas(
    current: Mapping[str, Mapping[str, Optional[float]]],
    reference: Mapping[str, Mapping[str, Optional[float]]],
    *,
    marginal_episodes: Optional[int] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for view in ALL_FINGER_VIEWS:
        cur_v = current.get(view) or {}
        ref_v = reference.get(view) or {}
        d_view: Dict[str, Optional[float]] = {}
        for k in (
            "joint_6class_acc",
            "joint_6class_macro_f1",
            "joint_6class_ece",
            "blind_3sku_acc",
            "blind_freshness_acc",
            "known_sku_freshness_acc",
        ):
            cv, rv = cur_v.get(k), ref_v.get(k)
            delta = round(float(cv - rv), 5) if (cv is not None and rv is not None) else None
            d_view[f"delta_{k}"] = delta
            if marginal_episodes and marginal_episodes > 0 and delta is not None and k in (
                "joint_6class_acc",
                "joint_6class_macro_f1",
                "joint_6class_ece",
            ):
                d_view[f"delta_{k}_per_100_eps"] = round(delta * 100.0 / marginal_episodes, 5)
        out[view] = d_view
    return out


def summarize_dataset_waves(episodes: Sequence[EpisodeRecord]) -> List[Dict[str, Any]]:
    """Summarize chronological collection waves present in a dataset (`wave_0`, `wave_1`, ...)."""
    by_wave: Dict[str, List[EpisodeRecord]] = {}
    for ep in episodes:
        wid = ep.wave_id or ep.collection_date or "wave_0"
        by_wave.setdefault(wid, []).append(ep)

    rows: List[Dict[str, Any]] = []
    cum_eps = 0
    cum_specs: set[str] = set()
    for idx, wid in enumerate(sorted(by_wave.keys())):
        eps = by_wave[wid]
        cum_eps += len(eps)
        wave_specs = {e.physical_specimen_id for e in eps if e.physical_specimen_id}
        cum_specs |= wave_specs
        dates = sorted({e.collection_date for e in eps if e.collection_date})
        rows.append(
            {
                "wave_index": idx,
                "wave_id": wid,
                "collection_dates": dates,
                "marginal_episodes": len(eps),
                "cumulative_episodes": cum_eps,
                "wave_unique_specimens": len(wave_specs),
                "cumulative_unique_specimens": len(cum_specs),
                "class_counts": dict(sorted(Counter(e.joint_label for e in eps).items())),
            }
        )
    return rows


class CollectionWaveTracker:
    """Persistent tracker for marginal Accuracy / Macro-F1 / ECE gains across collection waves."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {
                "schema": WAVE_TRACKER_SCHEMA,
                "split_status": SPLIT_STATUS_PROVISIONAL,
                "validation_split_manifest_id": "",
                "validation_split_name": "",
                "frozen_gen5_baseline": None,
                "waves": [],
            }
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, state: Dict[str, Any]) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    def set_frozen_gen5_baseline(
        self,
        *,
        eval_report: Mapping[str, Any],
        checkpoint_path: str,
        dataset_sha256: str,
        split_manifest_id: str,
        split_status: str = SPLIT_STATUS_PROVISIONAL,
        validation_split_name: str = "val",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Record the frozen Gen 5 baseline metrics on the independent validation set."""
        if split_status not in VALID_SPLIT_STATUSES:
            raise ValueError(f"Invalid split_status {split_status!r}")
        if validation_split_name == FINAL_HOLDOUT_SPLIT_NAME:
            raise PermissionError(
                "CollectionWaveTracker MUST use an independent validation set, NEVER `final_holdout`."
            )

        state = self.load()
        state["split_status"] = split_status
        state["validation_split_manifest_id"] = split_manifest_id
        state["validation_split_name"] = validation_split_name
        state["frozen_gen5_baseline"] = {
            "checkpoint_path": str(checkpoint_path),
            "dataset_sha256": str(dataset_sha256),
            "split_manifest_id": str(split_manifest_id),
            "split_status": str(split_status),
            "validation_split_name": str(validation_split_name),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scalars": _extract_wave_summary_scalars(eval_report),
            "notes": notes,
        }
        self._save(state)
        return state["frozen_gen5_baseline"]

    def record_wave(
        self,
        *,
        wave_id: str,
        wave_index: int,
        cumulative_episodes: int,
        marginal_episodes_added: int,
        unique_specimens: int,
        eval_report: Mapping[str, Any],
        run_id: str,
        checkpoint_path: str,
        dataset_sha256: str,
        split_manifest_id: str,
        split_status: str = SPLIT_STATUS_PROVISIONAL,
        validation_split_name: str = "val",
        collection_dates: Optional[Sequence[str]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Append a collection wave evaluation and compute deltas vs Gen 5 & prior wave."""
        if split_status not in VALID_SPLIT_STATUSES:
            raise ValueError(f"Invalid split_status {split_status!r}")
        if validation_split_name == FINAL_HOLDOUT_SPLIT_NAME:
            raise PermissionError(
                "CollectionWaveTracker MUST evaluate waves on an independent validation set, "
                "NEVER `final_holdout`."
            )

        state = self.load()
        scalars = _extract_wave_summary_scalars(eval_report)
        baseline = state.get("frozen_gen5_baseline")
        delta_vs_gen5 = (
            _compute_deltas(scalars, baseline["scalars"])
            if isinstance(baseline, Mapping) and baseline.get("scalars")
            else None
        )

        waves: List[Dict[str, Any]] = list(state.get("waves") or [])
        prev_wave = waves[-1] if waves else None
        delta_vs_prev = (
            _compute_deltas(
                scalars,
                prev_wave["scalars"],
                marginal_episodes=marginal_episodes_added,
            )
            if isinstance(prev_wave, Mapping) and prev_wave.get("scalars")
            else None
        )

        entry: Dict[str, Any] = {
            "wave_index": int(wave_index),
            "wave_id": str(wave_id),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": str(run_id),
            "checkpoint_path": str(checkpoint_path),
            "dataset_sha256": str(dataset_sha256),
            "split_manifest_id": str(split_manifest_id),
            "split_status": str(split_status),
            "validation_split_name": str(validation_split_name),
            "collection_dates": list(collection_dates or ()),
            "cumulative_episodes": int(cumulative_episodes),
            "marginal_episodes_added": int(marginal_episodes_added),
            "unique_specimens": int(unique_specimens),
            "scalars": scalars,
            "delta_vs_gen5_baseline": delta_vs_gen5,
            "delta_vs_previous_wave": delta_vs_prev,
            "notes": notes,
        }

        # Replace if same wave_id re-logged cleanly, else append in order
        waves = [w for w in waves if w.get("wave_id") != wave_id]
        waves.append(entry)
        waves.sort(key=lambda w: int(w.get("wave_index", 0)))
        state["waves"] = waves
        state["split_status"] = split_status
        state["validation_split_manifest_id"] = split_manifest_id
        state["validation_split_name"] = validation_split_name
        self._save(state)
        return entry

    def render_markdown(self) -> str:
        """Render a concise Markdown progression table across waves vs frozen Gen 5."""
        state = self.load()
        split_status = state.get("split_status", SPLIT_STATUS_PROVISIONAL)
        baseline = state.get("frozen_gen5_baseline")
        waves = state.get("waves") or []

        def _pct(v: Optional[float]) -> str:
            return f"{v * 100:.1f}%" if v is not None else "—"

        def _pp(v: Optional[float]) -> str:
            return f"{v * 100:+.1f} pp" if v is not None else "—"

        def _f(v: Optional[float]) -> str:
            return f"{v:.4f}" if v is not None else "—"

        def _df(v: Optional[float]) -> str:
            return f"{v:+.4f}" if v is not None else "—"

        lines = [
            f"## Incremental Collection-Wave Progression ({split_status})",
            "",
            f"- **Split Status:** `{split_status}` (Validation split: `{state.get('validation_split_manifest_id', 'n/a')}` / `{state.get('validation_split_name', 'val')}`)",
        ]
        if baseline:
            b4 = (baseline.get("scalars") or {}).get(FINGER_VIEW_4F) or {}
            b2s = (baseline.get("scalars") or {}).get(FINGER_VIEW_SIM_2F_STRONGEST) or {}
            b2im = (baseline.get("scalars") or {}).get(FINGER_VIEW_SIM_2F_INDEX_MIDDLE) or {}
            lines.append(
                f"- **Frozen Gen 5 Baseline (`{baseline.get('checkpoint_path', '')}`):** "
                f"4F Acc={_pct(b4.get('joint_6class_acc'))}, F1={_pct(b4.get('joint_6class_macro_f1'))}, ECE={_f(b4.get('joint_6class_ece'))} | "
                f"Sim-2F(Strong) Acc={_pct(b2s.get('joint_6class_acc'))} | "
                f"Sim-2F(Idx+Mid) Acc={_pct(b2im.get('joint_6class_acc'))}"
            )
        lines.append("")
        if not waves:
            lines.append("_No collection waves recorded yet._")
            return "\n".join(lines)

        lines.extend(
            [
                "| Wave | +Eps (Cum) | 4F Acc (vs Gen5 / Prev) | 4F Macro-F1 (vs Gen5) | 4F ECE (vs Gen5) | Sim-2F Strong Acc | Sim-2F Idx+Mid Acc |",
                "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for w in waves:
            s4 = (w.get("scalars") or {}).get(FINGER_VIEW_4F) or {}
            s2s = (w.get("scalars") or {}).get(FINGER_VIEW_SIM_2F_STRONGEST) or {}
            s2im = (w.get("scalars") or {}).get(FINGER_VIEW_SIM_2F_INDEX_MIDDLE) or {}
            dg4 = ((w.get("delta_vs_gen5_baseline") or {}).get(FINGER_VIEW_4F)) or {}
            dp4 = ((w.get("delta_vs_previous_wave") or {}).get(FINGER_VIEW_4F)) or {}

            acc_cell = f"{_pct(s4.get('joint_6class_acc'))} ({_pp(dg4.get('delta_joint_6class_acc'))} / {_pp(dp4.get('delta_joint_6class_acc'))})"
            f1_cell = f"{_pct(s4.get('joint_6class_macro_f1'))} ({_pp(dg4.get('delta_joint_6class_macro_f1'))})"
            ece_cell = f"{_f(s4.get('joint_6class_ece'))} ({_df(dg4.get('delta_joint_6class_ece'))})"
            lines.append(
                f"| `{w.get('wave_id')}` | +{w.get('marginal_episodes_added', 0)} ({w.get('cumulative_episodes', 0)}) | "
                f"{acc_cell} | {f1_cell} | {ece_cell} | "
                f"{_pct(s2s.get('joint_6class_acc'))} | {_pct(s2im.get('joint_6class_acc'))} |"
            )
        return "\n".join(lines)
