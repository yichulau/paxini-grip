# WS-D Specimen Evaluation `--qc-hook` Integration Note (for QC Monitor Owner)

This note documents how `scripts/qc_monitor.py` should invoke `scripts/run_specimen_eval.py` when new worker shift or negative-control data arrives, and the exact non-bread `.npz` format required to unblock **P1-3**.

## 1. Exact QC Hook Command

```bash
.venv/bin/python scripts/run_specimen_eval.py \
    --qc-hook \
    --new-data-dir /path/to/incoming_worker_shift_or_negatives \
    --output-dir reports/ws_d/specimen_eval
```

- `--new-data-dir` is repeatable (`--new-data-dir dir1 --new-data-dir dir2`).
- If the historical HF snapshot is present locally (or passed via `--data-dir` / `--feature-cache`), `--qc-hook` runs the full evaluation suite, scores all models (Frozen Gen 5, B'/C'/E', and classical/hierarchical baselines) on both historical splits and discovered real non-bread recordings, and updates `specimen_eval_report.json` + `specimen_eval_report.md`.
- If no historical raw data directory is available on the QC host, `--qc-hook` still enforces the 440-episode holdout lockout, atomically updates sticky `prospective_reservation_rule.json`, persists any discovered real non-bread `.npz` tensors into `non_bread_registry.json` + `non_bread_tensor_cache.npz`, and exits `0`.

## 2. Expected Non-Bread Raw `.npz` Input Format

`scripts/run_specimen_eval.py --qc-hook --new-data-dir <dir>` automatically discovers genuine raw `.npz` non-bread recordings from:
1. **WS-C negative collection stores (PR #25)**: `negative_manifest.json` (`paxini_negative_manifest_v1`) referencing `<bucket>/<NEG-*>.npz` + `<bucket>/<NEG-*>_meta.json` (`negative_label: "negative|<surface>"`, `is_negative_control: true`, `is_bread: false`).
2. **Standard shift manifests & zip archives**: `manifest.json` inside unpacked directories or `.zip` shift archives whose episode metadata has `negative_label: "negative|..."` or an `object_label`/`product_identity`/`ground_truth_label` matching the QC monitor negative categories (`empty_pinch`, `empty_paper_bag`, `wooden_table`, `plastic_bottle`, `metal_spoon`, `folded_towel`, `kitchen_sponge`, `tissue_paper`, `rubber_silicone`, `foam`, `table`, `laptop`, `mouse_pad`, `sponge`, `fabric`, `finger_on_finger`).
3. **Loose / nested raw `.npz` files** paired with a sibling `<stem>_meta.json` (or `<stem>.json`).

### Required `.npz` Arrays & Metadata Fields
- **`.npz` arrays** (all finite, `T >= 4`, `n_fingers in {2, 4}`, `85` taxels, `3` axes):
  - `timestamps_s`: `(T,)` float64
  - `tactile_taxels`: `(T, n_fingers, 85, 3)` int16/float32
  - `resultant_wrench`: `(T, n_fingers, 3)` float32
  - `contact_metrics` (optional): `(T, n_fingers, 3)` float32
- **Metadata fields**:
  - `finger_names`: list of length `n_fingers` (e.g. `["Index-Tip", "Middle-Tip", "Ring-Tip", "Little-Tip"]` for `4F`, or `["Index-Tip", "Middle-Tip"]` for `native_2F`). `4F`, `simulated_2F_index_middle`, and `native_2F` are kept strictly separate.
  - `negative_label` (preferred: `"negative|<surface>"`) or non-bread `object_label`/`ground_truth_label`.
  - `source_provenance`: `"original_physical"` (synthetic/mock/replay/augmented/derived files are automatically rejected).
  - `batch_id` or `session_id`, `calibration_id`, and `recorded_utc` / `captured_at` (ISO-8601 UTC or Unix epoch s/ms).
  - Optional `negative_specimen_id` / `object_instance_id` for multi-pinch grouping (otherwise repeated pinches are grouped by `(batch_or_session_id, negative_label, calibration_id)` and NEVER counted as independent specimens).

### Files Automatically Rejected as Non-Evidence
- Synthetic Gaussian-noise probes or any record with synthetic/mock/replay/derived provenance.
- Summary-only telemetry logs (`.jsonl` or `.json` without raw 91 Hz `.npz` arrays).
- Corrupt, truncated, NaN/Inf, wrong-shape, or unlabelled `.npz` files.
- Protected hard-surface session files (`hard_surface`, `yc_hard`, `b82b8bfc`).

## 3. Incremental Persistence & `--output-dir` Behavior Across QC Runs
Discovered negatives and their extracted feature tensors are persisted atomically in `--output-dir`:
- `prospective_reservation_rule.json` — sticky across reruns; never drops previously reserved episodes.
- `non_bread_registry.json` + `non_bread_tensor_cache.npz` — retains previously discovered genuine raw `.npz` negatives across incremental uploads so a subsequent shift without negatives never silently reverts P1-3 back to `BLOCKED`.
  - WS-C `quarantine/rejected` and `quarantine/review` paths and any record with QC status `REJECTED`/`REVIEW` or `training_eligible: false` are automatically excluded and purged from persisted registries.
  - Zip-sourced non-bread recordings store their `source_zip_path` and `source_zip_member` so their feature tensors can be rebuilt even if `non_bread_tensor_cache.npz` is regenerated.

### What Happens If the QC Monitor Uses a Different `--output-dir`
- In standard operation, the QC monitor should pass `--output-dir reports/ws_d/specimen_eval` so the repository's canonical `prospective_reservation_rule.json` is updated in-place.
- **Fail-closed guarantee even with a different `--output-dir`:** if the QC monitor invokes `--qc-hook` with a separate `--output-dir` (so `reports/ws_d/specimen_eval/prospective_reservation_rule.json` is not modified), **all guarded trainers (`scripts/train_tacnet_v2.py`, `scripts/continuous_train.py`, `scripts/run_colab_gen6_pipeline.py`, `scripts/run_colab_ablation_ae.py`, and `paxini_grip.task_training.load_task_samples_from_dataset_dirs`) STILL block every unknown/new SHA, unseen batch, claimed-vs-computed hash mismatch, forged parent claim, and post-`2027-01-01T00:00:00Z` episode** via the fixed canonical WS-B split manifest allowlist (`EXPECTED_P6_SHA256`), pinned cutoff rule, `_verified_npz_path` + post-decode array re-hashing (`assert_training_allowed`), and attested Drive feature-cache verification (`verify_feature_cache`, which loads the policy before any cache reuse and aborts on unsafe, tampered, or old/unproven caches).
- Callers may additionally pass `--prospective-rule <custom_output_dir>/prospective_reservation_rule.json` to `train_tacnet_v2.py` or `continuous_train.py`: custom rules are **strictly additive** (the canonical rule is always loaded, cutoff is pinned `<= 2027-01-01T00:00:00Z` with required matching `historical_manifest_p6_sha256`, and all restrictions are unioned).
