"""Gen 6 Experiment Infrastructure (`paxini_grip.experiments`).

Provides:
  - Deterministic dataset manifest & SHA-256 fingerprinting with local HF cache discovery
  - Pluggable Split Manifests (`PROVISIONAL` grouped splits + external `WS-B FINAL` manifests)
    with fail-closed `final_holdout` lockout guard
  - Standardised multi-view metric evaluator (4F, sim-2F strongest, sim-2F Index+Middle, real-2F;
    blind 3-SKU, blind freshness, known-SKU freshness, joint 6-class, calibration, OOD)
  - Append-only JSONL Experiment Registry preserving both completed and failed runs
  - Incremental Collection-Wave Tracker against frozen Gen 5 baseline
  - Weakness Exporter formatted for WS-C `weaknesses_latest.md`
"""
from __future__ import annotations

from .fingerprint import (
    DATASET_MANIFEST_SCHEMA,
    DEFAULT_HF_DATASET_REPO,
    DEFAULT_OOD_OBJECT_LABELS,
    DatasetFingerprint,
    EpisodeRecord,
    compute_dataset_fingerprint,
    compute_file_sha256,
    discover_ood_episodes_from_snapshot,
    discover_shift_episodes_from_snapshot,
    load_dataset_manifest,
    resolve_hf_dataset_cache,
    save_dataset_manifest,
)
from .metrics import (
    ALL_FINGER_VIEWS,
    DEFAULT_FRESHNESS_LABELS,
    DEFAULT_SKUS,
    FINGER_VIEW_4F,
    FINGER_VIEW_REAL_2F,
    FINGER_VIEW_SIM_2F_INDEX_MIDDLE,
    FINGER_VIEW_SIM_2F_STRONGEST,
    FIXED_2F_PAIR,
    EpisodePredictionSample,
    compute_classification_metrics,
    compute_ood_metrics,
    compute_view_metrics,
    evaluate_model_on_episodes,
    slice_episode_for_finger_view,
)
from .registry import (
    EXPERIMENT_REGISTRY_SCHEMA,
    REQUIRED_RUN_FIELDS,
    VALID_RUN_STATUSES,
    ExperimentRegistry,
    ExperimentRunRecord,
    format_registry_table,
    generate_run_id,
    validate_experiment_record,
)
from .splits import (
    FINAL_HOLDOUT_SPLIT_NAME,
    FORBIDDEN_HOLDOUT_PURPOSES,
    SPLIT_MANIFEST_SCHEMA,
    SPLIT_STATUS_PROVISIONAL,
    SPLIT_STATUS_WS_B_FINAL,
    VALID_SPLIT_STATUSES,
    HoldoutAccessError,
    SplitManifest,
    assert_holdout_access_allowed,
    build_provisional_group_split,
    build_provisional_specimen_split,
    filter_out_final_holdout,
    load_external_split_manifest,
    select_split_episodes,
)
from .wave_tracker import (
    WAVE_TRACKER_SCHEMA,
    CollectionWaveTracker,
    summarize_dataset_waves,
)
from .weakness_exporter import (
    export_weaknesses_markdown,
    extract_weaknesses,
    render_weaknesses_markdown,
)

__all__ = [
    "ALL_FINGER_VIEWS",
    "CollectionWaveTracker",
    "DATASET_MANIFEST_SCHEMA",
    "DEFAULT_FRESHNESS_LABELS",
    "DEFAULT_HF_DATASET_REPO",
    "DEFAULT_OOD_OBJECT_LABELS",
    "DEFAULT_SKUS",
    "DatasetFingerprint",
    "EXPERIMENT_REGISTRY_SCHEMA",
    "EpisodePredictionSample",
    "EpisodeRecord",
    "ExperimentRegistry",
    "ExperimentRunRecord",
    "FINAL_HOLDOUT_SPLIT_NAME",
    "FINGER_VIEW_4F",
    "FINGER_VIEW_REAL_2F",
    "FINGER_VIEW_SIM_2F_INDEX_MIDDLE",
    "FINGER_VIEW_SIM_2F_STRONGEST",
    "FIXED_2F_PAIR",
    "FORBIDDEN_HOLDOUT_PURPOSES",
    "HoldoutAccessError",
    "REQUIRED_RUN_FIELDS",
    "SPLIT_MANIFEST_SCHEMA",
    "SPLIT_STATUS_PROVISIONAL",
    "SPLIT_STATUS_WS_B_FINAL",
    "SplitManifest",
    "VALID_RUN_STATUSES",
    "VALID_SPLIT_STATUSES",
    "WAVE_TRACKER_SCHEMA",
    "assert_holdout_access_allowed",
    "build_provisional_group_split",
    "build_provisional_specimen_split",
    "compute_classification_metrics",
    "compute_dataset_fingerprint",
    "compute_file_sha256",
    "compute_ood_metrics",
    "compute_view_metrics",
    "discover_ood_episodes_from_snapshot",
    "discover_shift_episodes_from_snapshot",
    "evaluate_model_on_episodes",
    "export_weaknesses_markdown",
    "extract_weaknesses",
    "filter_out_final_holdout",
    "format_registry_table",
    "generate_run_id",
    "load_dataset_manifest",
    "load_external_split_manifest",
    "render_weaknesses_markdown",
    "resolve_hf_dataset_cache",
    "save_dataset_manifest",
    "select_split_episodes",
    "slice_episode_for_finger_view",
    "summarize_dataset_waves",
    "validate_experiment_record",
]
