# WS-C1 Audit: Pipeline Parity & Incomplete-Release Trace Analysis

**Dataset audited:** `YiChuLau/paxini-paper-bag-tactile-91hz` (HF revision `f5e872b406ffda029930e7fd7c828658adadd386`, cached in `/Users/yclau/.cache/paxini-hf-shared`)  
**Scope:** All `151` recorded shift `.zip` archives (`2026-12-28` through `2026-12-31`), deduplicated by `raw_tactile_sha256`, excluding non-episode `shift_meta.json`.  
**Ownership boundary respected:** `paxini_grip/challenge_runner.py` `AutoTareTracker` sites (`:2154`, `:2669`, `:2757-2764`) were audited read-only and NOT edited (owned by WS-A).

---

## 1. Quantitative Incomplete-Release Trace Breakdown (151 Shift Zips, 3,707 Unique Episodes)

| Metric | Count | Share |
| :--- | ---: | ---: |
| Shift `.zip` archives scanned | **151** | 100.0% |
| Unique tactile episodes (`raw_tactile_sha256`) | **3,707** | 100.0% |
| `GOLD` episodes | **2,239** | 60.40% |
| `REVIEW` quarantined episodes | **1,450** | 39.12% |
| `REJECTED` episodes | **18** | 0.49% |
| Episodes flagged `incomplete_release` | **1,195** | **32.24% of all episodes (82.4% of `REVIEW`)** |
| Episodes flagged `excessive_movement_artefacts` | **280** | 7.55% |
| Episodes flagged `abnormal_sampling_gaps` | **71** | 1.92% |
| Episodes flagged `unusable_contact_duration` | **16** | 0.43% |
| Episodes flagged `missing_sensor_frames` | **2** | 0.05% |

### Root-Cause Classification of All 1,195 `incomplete_release` Quarantines

| Root Cause (`IncompleteReleaseCause`) | Count | % of `incomplete_release` | Physical / Algorithmic Mechanism |
| :--- | ---: | ---: | :--- |
| **`active_finger_broad_strap_offset`** | **783** | **65.52%** | Active pinching finger dropped below strict local taxel contact (`hot_taxels < 2`, `max_lsb <= 2`), terminating `WorkerModeController` after `0.15 s`, while broad 1–2 LSB strap/elastomer preload kept resultant `Fz >= 0.35 N`. |
| **`viscoelastic_slow_rebound`** | **167** | **13.97%** | Active finger was still monotonically unloading (`slope <= -0.5 N/s`) when the `0.15 s` debounce tail ended. |
| **`held_or_premature_recontact`** | **101** | **8.45%** | Active finger still had local taxel load (`hot_taxels >= 2`) or began a new touch during the release tail. |
| **`non_contact_finger_stuck_baseline`** | **99** | **8.28%** | An idle non-pinching finger held a flat stuck baseline (`>= 0.35 N` up to `2.1+ N`, `hot_tail < 2`) while active pinching fingers cleanly released to `0.0 N`; `evaluate_episode_qc` took `np.max` across all fingers. |
| **`raw_vs_calibrated_mismatch`** | **25** | **2.09%** | Calibrated tail released cleanly (`< 0.35 N`), but `WorkerDatasetSink` evaluated `evaluate_episode_qc` on un-tared raw `wrench_seq`. |
| **`timeout_or_truncated`** | **20** | **1.67%** | Episode hit the `4.5 s` contact duration ceiling or ended near peak without unloading. |

### Concentration by Device, Finger, and Sensor Health
- **By device:** `glove_win_02` accounts for **1,104 / 1,195 (92.4%)** of all `incomplete_release` episodes (`glove_win_01`: 54, `glove_win_03`: 37).
- **By offending finger:** `Middle-Tip` (465), `Little-Tip` (344), `Index-Tip` (178), `Ring-Tip` (177), `Thumb-Tip` (31).
- **Co-occurring sensor health faults in `incomplete_release`:**
  - **435 / 1,195 (36.4%)** exhibited a flat `stuck_baseline` on at least one finger.
  - **43 / 1,195 (3.6%)** exhibited a `zero_stuck` dead finger channel.

---

## 2. Worker Mode vs Challenge Mode Pipeline Parity Audit

| Stage | Severity | Worker Mode (`worker_mode.py`) | Challenge Mode (`challenge_runner.py`) | Resolution |
| :--- | :---: | :--- | :--- | :--- |
| 1. Hardware connect & zero-tare | `PARITY_OK` | `_open_boards(..., True)` via single `stream_auto_push_resilient` gateway; stationary drift hardware re-zero on `R`. | `_open_boards(ports, baud, calibrate)` via single `stream_auto_push_resilient` gateway. | Parity verified. |
| 2. Software taring & baseline drift | `P1` | `SafeCalibrationManager` (`SoftwareTare(auto_track=False)`) + per-taxel median subtraction; prior drift monitor stopped checking above `abs(fz) >= 1.5 N`. | `AutoTareTracker` tracks resultant `(Fx,Fy,Fz)` drift only (`challenge_runner.py` sites owned by WS-A). | **Fixed in WS-C:** `SensorHealthMonitor` (`paxini_grip/sensor_health.py`) detects stuck elevated baselines & drift at any steady force level, dead taxels, stuck-constant taxels, and zero-stuck fingers. |
| 3. Feature extraction (`extract_episode_tensors`) | `P1` | `_pinch_to_episode_tensors()` feeds `pinch.raw_taxels` + `pinch.raw_forces` (matching raw `.npz` tensors consumed by offline trainers) with calibrated `pinch.metrics`; calibrated `qc_wrench_seq` is used strictly for QC. | Passes `AutoTareTracker` tare-corrected `ep_wrench` with raw taxels (outside game mode) + `ep_metrics`. | **Documented:** Live worker inference stays on `raw_taxels`/`raw_forces` to avoid train/serve skew against offline trainers; Challenge Mode resultant-wrench taring remains owned by WS-A. |
| 4. Episode QC & release guidance | `P0` | `WorkerDatasetSink` evaluated `evaluate_episode_qc` on un-tared raw wrench; `_qc_reason_to_guidance` had no `incomplete_release` branch and fell back to `quality_sensor_fault`. | Uses `evaluate_bag_entry_guard` on tare-corrected wrench; release debounce frames are not appended to `ep_wrench`. | **Fixed in WS-C:** `evaluate_episode_qc` & `VisuoTactileDatasetRecorder.save_episode` accept optional `qc_wrench_seq` (calibrated) while preserving raw `.npz` + `raw_tactile_sha256`; added localized `quality_incomplete_release` guidance in EN/ID/ZH/MS. |
| 5. Contact detection & hysteresis | `P2` | Canonical `is_fingertip_contact(..., threshold_n=0.35, threshold_lsb=3, holding=per_finger, relaxed=False)`. | Canonical `is_fingertip_contact` (`collect-bag` uses global `in_contact` as `holding`; `challenge` uses per-finger `was_active[name]`). | Documented; canonical detector preserved. |
| 6. Release debounce & pre/post tail | `P2` | `release_debounce_s=0.15 s` appended to `CapturedPinch`; no pre-contact ring buffer. | `_RELEASE_S=0.12 s` NOT appended to `ep_wrench`. | Documented; `challenge_runner.py` untouched per WS-A boundary. |

---

## 3. Derived `Index-Tip` + `Middle-Tip` Export (WS-C Addendum)

Implemented in `paxini_grip/derived_export.py` (`export_index_middle_pair_from_dir`, `export_index_middle_pair_from_zip`, `select_index_middle_indices`):
- Strict **sensor-name channel selection** (`["Index-Tip", "Middle-Tip"]`) — NEVER index `[0, 1]` or strongest-two heuristic.
- Prevents the `Thumb-Tip, Index-Tip, Middle-Tip, Ring-Tip` -> `[0, 1]` (Thumb+Index) corruption bug by selecting indices `[1, 2]`.
- Rejects `Thumb-Tip, Middle-Tip, Ring-Tip, Little-Tip` (`missing_index_tip`), recorder default `("Ring-Tip", "Little-Tip")` (`recorder_default_finger_names_unknown`), missing names, duplicate names, and channel-count mismatches.
- Writes into a separate output directory, sets `derived_view="index_middle_pair"`, `genuine_two_finger=False`, `orientation_verified=False`, `re_tared=False`, `source_provenance="derived"`, copies `physical_specimen_id` & source SHA, and asserts source SHA-256 unchanged after export.
