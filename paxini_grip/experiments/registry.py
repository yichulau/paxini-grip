"""Append-only JSONL Experiment Registry with strict schema validation and query API.

Every logged run (both `completed` and `failed`) MUST contain all required provenance,
dataset-fingerprint, split-status (`PROVISIONAL` vs `WS-B FINAL`), latency, and metric
fields. Failed/unsuccessful runs are preserved permanently so negative results are never
lost or cherry-picked.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence
import uuid

from paxini_grip.model_registry import get_git_commit_sha

from .splits import SPLIT_STATUS_PROVISIONAL, VALID_SPLIT_STATUSES

EXPERIMENT_REGISTRY_SCHEMA = "paxini_experiment_registry_v1"

VALID_RUN_STATUSES = ("completed", "failed")

REQUIRED_RUN_FIELDS = (
    "run_id",
    "timestamp",
    "hypothesis",
    "reason",
    "model_family",
    "dataset_manifest_path",
    "dataset_sha256_fingerprint",
    "preprocessing_version",
    "split_manifest_id",
    "split_status",
    "seeds",
    "hyperparameters",
    "checkpoint_path",
    "export_version",
    "cpu_latency_ms",
    "status",
    "metrics",
)


def generate_run_id(prefix: str = "exp") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{short}"


def validate_experiment_record(record: Mapping[str, Any]) -> List[str]:
    """Validate all mandatory Experiment Registry fields; return list of error strings."""
    errors: List[str] = []
    for key in REQUIRED_RUN_FIELDS:
        if key not in record:
            errors.append(f"Missing required experiment field: {key!r}")

    if errors:
        return errors

    for non_empty_str in (
        "run_id",
        "timestamp",
        "hypothesis",
        "reason",
        "model_family",
        "preprocessing_version",
        "split_manifest_id",
    ):
        val = record.get(non_empty_str)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Field {non_empty_str!r} must be a non-empty string")

    sha = str(record.get("dataset_sha256_fingerprint") or "").strip().lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        errors.append(
            f"Field 'dataset_sha256_fingerprint' must be a 64-char hex SHA-256 string, got {sha!r}"
        )

    split_status = str(record.get("split_status") or "").strip()
    if split_status not in VALID_SPLIT_STATUSES:
        errors.append(
            f"Field 'split_status' must be one of {VALID_SPLIT_STATUSES}, got {split_status!r}"
        )

    status = str(record.get("status") or "").strip()
    if status not in VALID_RUN_STATUSES:
        errors.append(f"Field 'status' must be one of {VALID_RUN_STATUSES}, got {status!r}")

    seeds = record.get("seeds")
    if not isinstance(seeds, list) or not all(isinstance(s, int) for s in seeds):
        errors.append("Field 'seeds' must be a list of integers")

    if not isinstance(record.get("hyperparameters"), dict):
        errors.append("Field 'hyperparameters' must be a dict")

    if not isinstance(record.get("metrics"), dict):
        errors.append("Field 'metrics' must be a dict")

    if not isinstance(record.get("dataset_manifest_path"), str):
        errors.append("Field 'dataset_manifest_path' must be a string")

    if not isinstance(record.get("checkpoint_path"), str):
        errors.append("Field 'checkpoint_path' must be a string")

    if not isinstance(record.get("export_version"), str):
        errors.append("Field 'export_version' must be a string")

    lat = record.get("cpu_latency_ms")
    if status == "completed":
        if lat is None:
            errors.append("Field 'cpu_latency_ms' must not be None when status == 'completed'")
        elif isinstance(lat, (int, float)):
            if float(lat) < 0:
                errors.append("Field 'cpu_latency_ms' must be non-negative")
        elif isinstance(lat, dict):
            if "mean_ms" not in lat:
                errors.append("Dict 'cpu_latency_ms' must contain 'mean_ms'")
        else:
            errors.append("Field 'cpu_latency_ms' must be a number or latency dict")
    elif lat is not None and not isinstance(lat, (int, float, dict)):
        errors.append("Field 'cpu_latency_ms' must be None, a number, or a latency dict")

    return errors


@dataclass
class ExperimentRunRecord:
    """Validated record stored as one JSON line in the Experiment Registry."""

    run_id: str
    timestamp: str
    hypothesis: str
    reason: str
    model_family: str
    dataset_manifest_path: str
    dataset_sha256_fingerprint: str
    preprocessing_version: str
    split_manifest_id: str
    split_status: str
    seeds: List[int]
    hyperparameters: Dict[str, Any]
    checkpoint_path: str
    export_version: str
    cpu_latency_ms: Any
    status: str
    metrics: Dict[str, Any]
    error_message: str = ""
    wave_id: str = ""
    git_commit: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": EXPERIMENT_REGISTRY_SCHEMA,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "hypothesis": self.hypothesis,
            "reason": self.reason,
            "model_family": self.model_family,
            "dataset_manifest_path": self.dataset_manifest_path,
            "dataset_sha256_fingerprint": self.dataset_sha256_fingerprint,
            "preprocessing_version": self.preprocessing_version,
            "split_manifest_id": self.split_manifest_id,
            "split_status": self.split_status,
            "seeds": list(self.seeds),
            "hyperparameters": dict(self.hyperparameters),
            "checkpoint_path": self.checkpoint_path,
            "export_version": self.export_version,
            "cpu_latency_ms": self.cpu_latency_ms,
            "status": self.status,
            "metrics": dict(self.metrics),
            "error_message": self.error_message,
            "wave_id": self.wave_id,
            "git_commit": self.git_commit,
            "notes": self.notes,
        }


def _extract_nested_metric(record: Mapping[str, Any], path: str) -> Optional[float]:
    """Dot-path lookup into `record['metrics']` (or top-level record)."""
    cur: Any = record.get("metrics", {})
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


def _latency_mean(lat: Any) -> Optional[float]:
    if isinstance(lat, (int, float)):
        return float(lat)
    if isinstance(lat, Mapping) and isinstance(lat.get("mean_ms"), (int, float)):
        return float(lat["mean_ms"])
    return None


class ExperimentRegistry:
    """Append-only JSONL experiment registry preserving both completed and failed runs."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def log_run(self, record: ExperimentRunRecord | Mapping[str, Any]) -> Dict[str, Any]:
        """Validate and append one experiment run record to the JSONL file."""
        payload = record.to_dict() if isinstance(record, ExperimentRunRecord) else dict(record)
        payload.setdefault("schema", EXPERIMENT_REGISTRY_SCHEMA)
        if not payload.get("git_commit"):
            payload["git_commit"] = get_git_commit_sha()

        errors = validate_experiment_record(payload)
        if errors:
            raise ValueError("Invalid experiment run record:\n  - " + "\n  - ".join(errors))

        # Prevent duplicate run_id collisions while remaining strictly append-only
        existing_ids = {r.get("run_id") for r in self.load_all()}
        if payload["run_id"] in existing_ids:
            raise ValueError(f"Duplicate run_id {payload['run_id']!r} already exists in {self.path}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, sort_keys=False) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
        return payload

    def load_all(self) -> List[Dict[str, Any]]:
        """Read every logged run (both completed and failed) in chronological append order."""
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        for lineno, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSONL line {lineno} in {self.path}: {exc}") from exc
        return rows

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        for r in self.load_all():
            if r.get("run_id") == run_id:
                return r
        return None

    def query(
        self,
        *,
        status: Optional[str] = None,
        model_family: Optional[str] = None,
        split_status: Optional[str] = None,
        split_manifest_id: Optional[str] = None,
        wave_id: Optional[str] = None,
        sort_by: Optional[str] = None,
        descending: bool = True,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Filter and sort logged experiment runs."""
        rows = self.load_all()
        filtered: List[Dict[str, Any]] = []
        for r in rows:
            if status and r.get("status") != status:
                continue
            if model_family and r.get("model_family") != model_family:
                continue
            if split_status and r.get("split_status") != split_status:
                continue
            if split_manifest_id and r.get("split_manifest_id") != split_manifest_id:
                continue
            if wave_id and r.get("wave_id") != wave_id:
                continue
            filtered.append(r)

        if sort_by:
            def _sort_key(rec: Dict[str, Any]) -> Tuple[int, float, str]:
                if sort_by == "timestamp":
                    return (0, 0.0, str(rec.get("timestamp") or ""))
                if sort_by == "cpu_latency_ms":
                    v = _latency_mean(rec.get("cpu_latency_ms"))
                    return (0 if v is not None else 1, float(v or 0.0), str(rec.get("run_id") or ""))
                v = _extract_nested_metric(rec, sort_by)
                return (0 if v is not None else 1, float(v if v is not None else -1e9), str(rec.get("run_id") or ""))

            filtered.sort(key=_sort_key, reverse=descending)

        if limit is not None and limit >= 0:
            filtered = filtered[:limit]
        return filtered

    @contextmanager
    def track_run(
        self,
        *,
        hypothesis: str,
        reason: str,
        model_family: str,
        dataset_manifest_path: str,
        dataset_sha256_fingerprint: str,
        preprocessing_version: str,
        split_manifest_id: str,
        split_status: str = SPLIT_STATUS_PROVISIONAL,
        seeds: Sequence[int] = (42,),
        hyperparameters: Optional[Mapping[str, Any]] = None,
        checkpoint_path: str = "",
        export_version: str = "",
        run_id: Optional[str] = None,
        wave_id: str = "",
        notes: str = "",
    ) -> Iterator[Dict[str, Any]]:
        """Context manager that guarantees even failed/crashing runs are persisted to JSONL.

        Yields a mutable `run_ctx` dict; the caller populates `run_ctx["metrics"]`,
        `run_ctx["cpu_latency_ms"]`, and optionally updates `checkpoint_path`/`export_version`.
        If an exception is raised inside the `with` block, a `status="failed"` entry is
        appended to the registry with `error_message` before re-raising.
        """
        ctx: Dict[str, Any] = {
            "run_id": run_id or generate_run_id(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hypothesis": hypothesis,
            "reason": reason,
            "model_family": model_family,
            "dataset_manifest_path": dataset_manifest_path,
            "dataset_sha256_fingerprint": dataset_sha256_fingerprint,
            "preprocessing_version": preprocessing_version,
            "split_manifest_id": split_manifest_id,
            "split_status": split_status,
            "seeds": [int(s) for s in seeds],
            "hyperparameters": dict(hyperparameters or {}),
            "checkpoint_path": checkpoint_path,
            "export_version": export_version,
            "cpu_latency_ms": None,
            "status": "completed",
            "metrics": {},
            "error_message": "",
            "wave_id": wave_id,
            "notes": notes,
        }
        try:
            yield ctx
        except Exception as exc:
            ctx["status"] = "failed"
            ctx["error_message"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4).strip()}"
            self.log_run(ctx)
            raise
        else:
            if ctx.get("status") not in VALID_RUN_STATUSES:
                ctx["status"] = "completed"
            self.log_run(ctx)


def format_registry_table(runs: Sequence[Mapping[str, Any]]) -> str:
    """Format queried experiment runs into a compact Markdown table."""
    if not runs:
        return "_No experiment runs matched the query._"

    lines = [
        "| Run ID | Status | Split Status | Model Family | 4F 6-Cls Acc | 4F Macro-F1 | Sim-2F (Strong) Acc | Sim-2F (Idx+Mid) Acc | Latency (ms) | Hypothesis |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in runs:
        acc4 = _extract_nested_metric(r, "finger_views.4f.joint_6class.accuracy")
        f14 = _extract_nested_metric(r, "finger_views.4f.joint_6class.macro_f1")
        acc2s = _extract_nested_metric(r, "finger_views.sim_2f_strongest.joint_6class.accuracy")
        acc2im = _extract_nested_metric(r, "finger_views.sim_2f_index_middle.joint_6class.accuracy")
        lat = _latency_mean(r.get("cpu_latency_ms"))

        def _fmt_pct(v: Optional[float]) -> str:
            return f"{v * 100:.1f}%" if v is not None else "—"

        lat_str = f"{lat:.2f}" if lat is not None else "—"
        hyp = str(r.get("hypothesis") or "").replace("|", "/")
        if len(hyp) > 64:
            hyp = hyp[:61] + "..."
        lines.append(
            f"| `{r.get('run_id', '')}` | `{r.get('status', '')}` | **{r.get('split_status', '')}** | "
            f"`{r.get('model_family', '')}` | {_fmt_pct(acc4)} | {_fmt_pct(f14)} | "
            f"{_fmt_pct(acc2s)} | {_fmt_pct(acc2im)} | {lat_str} | {hyp} |"
        )
    return "\n".join(lines)
