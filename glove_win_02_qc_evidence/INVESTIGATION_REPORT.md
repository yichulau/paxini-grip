# Reconciliation note — 1 January 2027

Three separate records:

1. Historical data investigation: the original report below. It is not a hardware acceptance result.
2. Implemented software fixes:
   - Evidence branch ws-c/glove-win-02-qc-evidence at 578e3925925abd3dd95ccd21af815c0611c49b00: deleted PILOT_PROTOCOL_DRAFT_ID_EN.md; authoritative protocol PILOT_PROTOCOL_AUTHORITATIVE_ID_EN.md; checker defaults fixed at 10-15 accepted GOLD, max 3 per specimen or bag, fresh remote revision check.
   - PR #25 ws-c/parity-health-incomplete-release at a44f38a5f6c6dd7fc8094e02c6cc6cfa2da36032: removed the drift-monitor ceiling abs(fz) < 1.5, so steady unloaded drift is detected when resting force reaches 1.5 N. Regression test: tests/test_worker_hardware.py::test_baseline_drift_detected_when_unloaded_resting_force_reaches_1_5_n.
   - Earlier PR #25 integrity fixes remain at ed69418d409a6d4ecdf474a090a7ed37d058863b. These are software changes, not physical validation.
   - Evidence branch later commit f23a3117da547930f341852a3d36ea6ecde83626: --layout no longer drops episodes, and the stale report instructions were marked superseded.
   - PR #25 later commit 42174578a3420ab64bfb5eb7578db3de898e7035: baseline-drift and stuck-baseline messages tell the worker to stop and call the supervisor, and not to recalibrate. Windows CI run 53006628536 on 4217457 succeeded: 584 passed, 5 skipped.
   - PR #25 later commit 56bcef128e2f876460bb957dbe028f3d7caf3c02: English worker guide drift row says stop and call the supervisor, do not recalibrate. Windows CI run 53007960312 on 56bcef1 succeeded: 584 passed, 5 skipped.
   - PR #25 later commit f2dcafa37a1f4cd3f57952f5f80a3bcdb6c84b17: worker guides say the pilot protocol takes precedence, and pilot warnings mean stop and call the supervisor.
   - PR #25 6dc86d323db96e673c4c1680aedfd77b90747b7f and 108ae86a60f0dc9a04f2a865ce25d5b528306d16: printed quick-start sheets (including the rendered Indonesian PDF), worker guides, and web collector messages tell pilot workers to stop and call the supervisor instead of retrying, replugging, or recalibrating after a warning. Windows CI run 53011716992 on 6dc86d3 succeeded: 584 passed, 5 skipped.
   - Latest PR #25 commit recorded here: 108ae86a60f0dc9a04f2a865ce25d5b528306d16. Check the PR for any later head. Mentions of ed69418 in the historical Windows-build section are not the current head.
3. Physical hardware validation: NONE so far. Do not call glove_win_02 healthy until a physical pilot passes.

## 1,215 versus 1,221

These numbers are different scopes, and the older clean-keep rule was too loose.

- GitHub report CLEAN_KEEP total across all gloves: **1,246**.
- Of that, glove_win_02 CLEAN_KEEP: **1,215**. glove_win_01: 27. glove_win_03: 4. 1,215 + 27 + 4 = 1,246.
- The rebuilt hold list removed 25 CLEAN_KEEP episodes whose unloaded tail was >= 0.45 N: 22 on glove_win_02 and 3 on glove_win_01.
- glove_win_02 CLEAN_KEEP after that removal: 1,215 - 22 = **1,193**.
- All-glove CLEAN_KEEP after that removal: 1,246 - 25 = **1,221**. glove_win_01 24 + glove_win_02 1,193 + glove_win_03 4 = 1,221.

The GitHub figure 1,215 is glove_win_02 only, before removing the 22 high-tail episodes. The later figure 1,221 is all three gloves after removing 25 high-tail episodes. Neither number is a physical validation.

# P0 Investigation & Verification Report — `glove_win_02` `incomplete_release`, Short Pilot Protocol, and PR #25 Windows Build

**Date:** 2026-12-31  
**Mode:** Strictly read-only with respect to datasets, worker laptops, MacBook, QC thresholds, PR #25, serial ports, and tracked repo files (`git status`: zero tracked edits).  
**Evidence directory:** `/Users/yclau/.t3/worktrees/paxini-grip/ws-c-glove-win-02-qc-9c54654aeef453ef/glove_win_02_qc_evidence`

---

## 0. Dataset Revision & WS-B Count Confirmation

- **Dataset:** `YiChuLau/paxini-paper-bag-tactile-91hz`
- **Pinned revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Current Hugging Face revision (checked live via `HfApi.dataset_info`):** `f5e872b406ffda029930e7fd7c828658adadd386` (last modified `2026-12-31 02:54:42+00:00`) — **UNCHANGED**.
- **Source scanned:** All **151** cached shift `.zip` archives (`2026-12-28` to `2026-12-31`), containing **68,125** raw episode entries deduplicated by canonical `raw_tactile_sha256` to **3,707** unique physical episodes.

| Device | Unique Recordings | `GOLD` | `REVIEW` | `REJECTED` | `incomplete_release` | `incomplete_release` Rate | Matches WS-B (`ws_b1_reconcile.md`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`glove_win_02`** | **3,446** | 2,163 | 1,268 | 15 | **1,104** | **32.04%** | Exact match (`1,104 / 3,446`) |
| **`glove_win_01`** | **139** | 71 | 67 | 1 | **54** | **38.85%** | Exact match (`54 / 139`) |
| **`glove_win_03`** | **122** | 5 | 115 | 2 | **37** | **30.33%** | Exact match (`37 / 122`) |
| **Total** | **3,707** | **2,239** | **1,450** | **18** | **1,195** | **32.24%** | Exact match (`1,195 / 3,707`) |

**Key top-line observation:** `glove_win_02` accounts for 92.4% of `incomplete_release` flags primarily because it produced **93.0% of all recorded episodes** (3,446 / 3,707). Its `incomplete_release` rate (**32.04%**) is actually **lower** than `glove_win_01` (**38.85%**) and virtually identical to `glove_win_03` (**30.33%**). This is a **fleet-wide hardware-elastomer + software-pipeline interaction**, compounded on `glove_win_02` by specific broken 3-sensor sessions and intermittent `Index-Tip` dead-channel epochs.

---

## 1. Root-Cause Investigation (`glove_win_02` vs `glove_win_01` / `glove_win_03`)

### 1.1 Primary Mechanism (The Smoking Gun)

Across all three gloves, the dominant physical/algorithmic mechanism behind `incomplete_release` is **broad `z = 2 LSB` resting baseline drift / strap-elastomer preload combined with a 3-way software blind spot**:

1. **Exact taxel signature:** Across all unloaded tails (`hot_taxels < 0.5`) of `incomplete_release` episodes, the raw taxel `z`-value histogram is:
   - **`z == 2 LSB`: 125,697 readings (99.99% of all non-zero taxels)**
   - **`z == 0 LSB`: 111,181 readings**
   - **`z == 1 LSB`: 0 readings**
   - **`z == 3 LSB`: 17 readings**
   - A median of **46.3 taxels** on `glove_win_02` (54.3 on `glove_win_01`, 36.7 on `glove_win_03`) sit uniformly at `z = 2 LSB` when the hand is unloaded. GEN4 firmware integrates these ~45–65 low-LSB taxels into a resultant normal force of **`Fz = 1.1–2.1 N` (median 1.50 N)**, even though **zero taxels reach `>= 3 LSB` on ALL fingers in 823 / 1,104 (74.5%)** of `glove_win_02` flagged episodes (`< 2` hot taxels in **966 / 1,104 = 87.5%**).
2. **Clear within-calibration drift curve (rules out static factory defect):**
   - `glove_win_02` (`131` calibration epochs):
     - Episode `#1` after calibration (`n=131`): `19.8%` `incomplete_release`, median `cal_tail3_fz = 0.20 N`
     - Episodes `#2–3` (`n=210`): `24.8%`, median `0.40 N`
     - Episodes `#4–10` (`n=475`): **`50.1%`**, median **`1.10 N`**
     - Episodes `#11–30` (`n=621`): **`47.7%`**, median **`1.10 N`**
     - Worst epochs climb from `0.0–0.3 N` on episodes #1–3 to `1.8–2.5 N` on the last 3 episodes (e.g. `cal_20261230T040947Z_a5564b6e`: `0.13 N -> 2.20 N`, 54/59 = 91.5% IR; `cal_20261229T023132Z_3dc7abb3`: `0.00 N -> 2.50 N`, 12/16 = 75.0% IR).
   - `glove_win_01` (`7` calibration epochs) shows the **exact same curve**: `ep #1`: `14.3%` (`0.40 N`) -> `ep #4–10`: `68.0%` (`1.40 N`) -> `ep #11–30`: `85.7%` (`1.60 N`).
   - `glove_win_03` (`6` calibration epochs) shows the **exact same curve**: `ep #1–3`: `8.3–16.7%` (`0.50 N`) -> `ep #11–30`: `38.1%` (`1.30 N`) -> `ep #31+`: `100.0%` (`3.45 N`).
3. **Three deployed software mechanisms interact with this `z = 2 LSB` drift:**
   - **Drift monitor blind spot (`worker_hardware.py` on `master`, line 1601):** `SafeCalibrationManager.apply()` checks drift ONLY when `abs(fz) < 1.5` (`if (not finger_contact) and steady and abs(fz) < 1.5 and delta_base >= 0.25`). Once baseline drift reaches `>= 1.5 N` (the exact median of flagged episodes!), the drift monitor goes blind.
   - **Contact-detector vs QC mismatch (`worker_mode.py`):** `WorkerModeController` ends recording `0.15 s` after `is_fingertip_contact` (`fz >= 0.35 AND hot_taxels >= 2 AND max_z >= 3`) returns `False` on all fingers. Because broad `z = 2 LSB` preload has `hot_taxels = 0`, `WorkerModeController` cleanly terminates the episode while `cal_fz` is still `1.1–2.1 N` — and never appends a pre-contact baseline buffer (so QC's `baseline_offset_n` reads `0.0 N` even when frame 0 is already drifted!).
   - **Un-tared raw QC & missing guidance on `master`:** `WorkerDatasetSink` evaluated `evaluate_episode_qc` on raw `wrench_seq` rather than `calibrated_wrench_n` (explaining 17/1,104 = 1.5% direct flips on `glove_win_02`), and `_qc_reason_to_guidance` lacked an `incomplete_release` branch (falling back to generic `quality_sensor_fault`).

### 1.2 Root-Cause Evaluation Table (All 9 Candidates)

| # | Candidate Root Cause | Verdict | `glove_win_02` Quantified Evidence (`n=3,446`, `IR=1,104`) | Comparison: `glove_win_01` (`n=139`, `IR=54`) & `glove_win_03` (`n=122`, `IR=37`) | Confidence |
| :-: | :--- | :---: | :--- | :--- | :---: |
| **1** | **Sensor drift / baseline not returning to zero** | **PRIMARY CAUSE (66.4% of IR)** | **733 / 1,104 (66.4%)** (`293` drifted unloaded baseline already `>= 0.35 N` with `< 2` hot taxels at frame 0 + `440` post-pinch broad `z = 2 LSB` residual with zero local contact taxels). **823 / 1,104 (74.5%)** have **0 hot taxels** across all fingers in the last 3 frames while `cal_tail3_fz` median = **1.50 N** and slope median = **0.000 N/s** (flat). IR jumps from **19.8%** (`ep #1`) to **50.1%** (`ep #4–10`). **888 / 1,104 (80.4%)** affect **>= 2 fingers simultaneously**. | **Identical fleet-wide behavior:** `glove_win_01`: **40/54 (74.1%)** (`17 + 23`), median tail `1.55 N`, `43/54` zero hot taxels, `49/54` multi-finger, IR jumps `14.3% -> 85.7%`. `glove_win_03`: **25/37 (67.6%)** (`13 + 12`), median tail `1.80 N`, `30/37` zero hot taxels. | **High** |
| **2** | **Stuck channels** | **SECONDARY CAUSE (3.8% of IR; plus dead-channel reliability issue)** | **Elevated flat stuck baseline (`min >= 0.35 N, range <= 0.20 N`):** `89 / 1,104` IR (`118 / 3,446` all); **42 / 1,104 (3.8%)** where a non-contact or flat-stuck finger caused IR. **Stuck-constant non-zero taxel (`std=0, z>=3`):** `7 / 3,446` (`7` IR). **Zero-stuck dead finger (`all-zero` entire ep):** `204 / 3,446` (`169` on `Index-Tip`, max streak `10`, including persistent dead `Index-Tip` epochs like `cal_20261228T111907Z_43240286` 4/4 all-zero and `cal_20261230T105739Z_7cb562f7` 13/21 all-zero). Zero-stuck does *not* directly raise `tail_fz`, so it causes silent data loss rather than `incomplete_release`. | `glove_win_01`: `9/54` elevated flat (notably `6/6` in broken `Thumb|Mid|Ring|Lit` layout), `3/54` non-contact flat cause, `2` stuck-const taxels, `14/139` zero-whole-ep (`Index-Tip` 10). `glove_win_03`: `3/37` elevated flat, `0` stuck-const taxels, `9/122` zero-whole-ep. | **High** |
| **3** | **Incorrect tare (incl. tare during contact)** | **MINOR / RULED OUT AS MAIN CAUSE (1.5% of IR)** | Exact tare offset `off_z = raw_fz - cal_fz` (unclamped frames) is **`0.00 N` median / p75** and **never exceeds `0.30 N`** (`max = 0.30 N`, `0` episodes `>= 0.35 N`, `0` negative tare `<= -0.10 N`). Why? `SafeCalibrationManager._has_load_pressure` explicitly refuses calibration whenever any finger has `abs(fz) > 0.35 N` or contact. Only **`17 / 1,104 (1.5%)`** IR episodes (all on 2026-12-30 with `off_z = 0.30 N` on `Middle-Tip`) pass on `calibrated_wrench_n` while failing on raw `resultant_wrench`. No evidence of tare-during-contact in any trace. | `glove_win_01`: `off_z = 0.00 N` on **139/139** episodes (`0` raw-vs-cal flips). `glove_win_03`: `off_z = 0.00 N` on **122/122** episodes (`0` flips). | **High** |
| **4** | **Calibration (drift blind spot & missing tare logging)** | **CONTRIBUTING CAUSE (enabler of #1)** | `131` calibration epochs (`calibration_valid = True` on 100%, `tare_offset = {}` empty in `calibration_and_sensor_health` on all episodes). `SafeCalibrationManager` accepted valid `0.0–0.3 N` baselines at start, but its `abs(fz) < 1.5 N` ceiling blinded drift detection once drift crossed `1.5 N`, and drift warnings did not block recording. **15 worst calibration epochs** (`n >= 10, IR >= 60%`) account for **462 / 1,104 (41.8%)** of all `glove_win_02` IR flags (`609` episodes total). | `glove_win_01`: `7` calibrations (same blind spot). `glove_win_03`: `6` calibrations (same blind spot). | **High** |
| **5** | **Firmware / sampling** | **RULED OUT AS IR CAUSE (GEN4 2-LSB quantization noted)** | Effective rate is healthy & identical across flagged vs unflagged: median **90.31 Hz** (flagged) vs **90.44 Hz** (unflagged); median `max_gap_s` **0.031 s** vs **0.031 s**; `abnormal_sampling_gaps` only `49/3,446 (1.4%)`, `missing_sensor_frames` `2/3,446 (0.06%)`. Note: GEN4 firmware never outputs `z == 1 LSB` in unloaded tails (`0` counts vs `125,697` at `z == 2 LSB`), indicating a hardware/firmware 2-LSB step/floor, though `firmware_version` is recorded as `"unknown"`. | `glove_win_01`: `89.11 Hz` (flagged) vs `89.12 Hz` (unflagged). `glove_win_03`: lower USB rate (`72.8 Hz` vs `74.9 Hz`) caused `86.9%` `excessive_movement_artefacts` pre-`fbc738f`, NOT higher IR (`30.3%`). | **High** (sampling) / **Medium** (internal FW 2-LSB behavior) |
| **6** | **Incomplete physical release by operator** | **SECONDARY CAUSE (11.8% of IR)** | **130 / 1,104 (11.8%)** combined: **113 / 1,104 (10.2%)** still have local contact taxels (`hot_taxels >= 2` on at least one finger) or premature re-contact in the last 3 frames + **17 / 1,104 (1.5%)** hit the `4.5 s` timeout or ended near peak without unloading. | `glove_win_01`: **3 / 54 (5.6%)** (`2` physical/recontact + `1` timeout). `glove_win_03`: **4 / 37 (10.8%)** (`1` physical/recontact + `3` timeout). | **High** |
| **7** | **Sensor ordering / `finger_names` layout** | **NOT THE CAUSE OF IR, BUT CRITICAL DATA-INTEGRITY DEFECT** | Checked strictly by **sensor NAME**: `glove_win_02` has 3 layouts: (a) `Index|Middle|Ring|Little` (`3,219` eps, `1,082` IR = **33.61%**), (b) `Thumb|Index|Middle|Ring` (`38` eps on 12-28, `15` IR = **39.47%**), (c) broken 3-sensor `Index|Middle|Little` missing `Ring-Tip` (`189` eps on 12-28/29, `7` IR = **3.70%** — *lower* IR, not higher!). Offending finger by NAME on `glove_win_02`: `Middle-Tip` (**443**), `Little-Tip` (**339**), `Index-Tip` (**166**), `Ring-Tip` (**155**), `Thumb-Tip` (**1**). Layout ordering does *not* cause `incomplete_release`, but broken 3-sensor sessions (`189` eps) and Thumb-first sessions (`38` eps) must be quarantined/segregated by name. | `glove_win_01`: `Thumb|Index|Middle|Ring` (`130` eps, `48` IR = 36.9%), `Index|Middle|Ring|Little` (`3` eps, `0` IR), broken `Thumb|Middle|Ring|Little` missing `Index-Tip` (`6` eps, `6` IR = **100%**, all `Little-Tip`). `glove_win_03`: `Thumb|Index|Middle|Ring` (`122` eps, `37` IR = 30.3%). | **High** |
| **8** | **Ground-truth collection implementation** | **MAJOR CONTRIBUTING CAUSE (16.5% cutoff + 1.5% raw-QC + 0 pre-contact frames)** | Three concrete implementation mechanisms on deployed `master`: **(a) `0.15 s` debounce cutoff on local taxels only** (`worker_mode.py`): `time_since_last_strict_contact_s` is locked at median **0.172 s** (identical in flagged & unflagged!). **182 / 1,104 (16.5%)** episodes were still actively unloading (`slope <= -0.5 N/s`, `< 2` hot taxels) when the `0.15 s` window truncated the recording. **(b) Raw wrench passed to `evaluate_episode_qc`**: caused **17 / 1,104 (1.5%)** false flags. **(c) Zero pre-contact baseline frames**: `WorkerModeController` starts recording on first `any_contact`, blinding QC's `baseline_offset_n` (`0.0 N` stored on nearly all episodes). **(d) No `incomplete_release` operator guidance** on `master`. | Same exact `0.172 s` debounce cutoff on `glove_win_01` (**8/54 = 14.8%** unloading cutoff) and `glove_win_03` (**5/37 = 13.5%** unloading cutoff). | **High** |
| **9** | **Incorrect QC logic (incl. last-3-frames rule)** | **NOT BROKEN THRESHOLDS; MINOR EDGE EFFECTS (0.7% last-3 vs last-1; 1.7% idle-finger max)** | **Last-3-frames averaging vs last-1-frame:** Disagrees on only **8 / 1,104 (0.7%)** episodes on `glove_win_02` (**0/54** on `win_01`, **0/37** on `win_03`) — so the 3-frame average itself does **not** misclassify genuine releases (`cal_tail3_fz` median `1.50 N` == `cal_last1_fz` median `1.50 N`). **Global `max` across all fingers:** Only **19 / 1,104 (1.7%)** episodes had ALL active pinching fingers cleanly below threshold while an idle non-contact finger exceeded threshold (`1/54` on `win_01`, `1/37` on `win_03`). **Why QC is actually *protecting* us:** `945 / 1,104 (85.6%)` flagged episodes have `cal_tail3_fz >= 1.0 N` (`1,078 / 1,104` triggered the `30% * peak` branch, only `9` triggered the `0.35 N` floor). In fact, **750 `GOLD` episodes on `glove_win_02`** still have drifted unloaded baselines `>= 0.45 N` that *slipped past* QC only because `peak_fz` was high! **Do NOT relax QC thresholds.** | `glove_win_01`: `0/54` last3-vs-last1 flips; `1/54` idle-finger-only; `48/54` have `cal_tail3 >= 1.0 N`. `glove_win_03`: `0/37` last3-vs-last1 flips; `1/37` idle-finger-only; `33/37` have `cal_tail3 >= 1.0 N`. | **High** |

### 1.3 Flagged vs Unflagged Telemetry Comparison (`glove_win_02`, `glove_win_01`, `glove_win_03`)

| Metric (Median [IQR]) | `glove_win_02` Flagged (`n=1,104`) | `glove_win_02` Unflagged (`n=2,342`) | `glove_win_01` Flagged (`n=54`) | `glove_win_01` Unflagged (`n=85`) | `glove_win_03` Flagged (`n=37`) | `glove_win_03` Unflagged (`n=85`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Residual `cal_tail3_fz` (N)** | **1.50** [1.13–1.81] | **0.30** [0.10–0.77] | **1.55** [1.27–1.89] | **0.53** [0.40–0.63] | **1.80** [1.40–2.87] | **0.40** [0.10–1.00] |
| **Residual `raw_tail3_fz` (N)** | **1.50** [1.13–1.87] | **0.30** [0.10–0.77] | **1.55** [1.27–1.89] | **0.53** [0.40–0.63] | **1.80** [1.40–2.87] | **0.40** [0.10–1.00] |
| **Final-frame `cal_last1_fz` (N)** | **1.50** [1.10–1.80] | **0.30** [0.10–0.80] | **1.55** [1.20–1.88] | **0.50** [0.40–0.60] | **1.80** [1.40–2.90] | **0.40** [0.10–1.00] |
| **Peak `cal_peak_fz` (N)** | **3.00** [2.40–3.90] | **3.50** [2.40–5.10] | **2.70** [2.13–3.70] | **3.50** [2.60–4.70] | **3.60** [2.80–4.40] | **5.20** [3.90–6.20] |
| **Start max `cal_start_max_fz` (N)** | **1.67** [1.37–1.97] | **1.10** [0.83–1.43] | **1.57** [1.37–1.93] | **1.00** [0.87–1.27] | **1.93** [1.50–2.60] | **1.20** [0.90–1.50] |
| **Time peak -> end (s)** | **1.69** [1.20–2.05] | **1.77** [1.33–2.05] | **1.61** [0.93–2.00] | **1.59** [1.00–1.91] | **1.44** [0.95–2.14] | **1.47** [0.83–1.98] |
| **Time since last strict contact (s)** | **0.172** [0.156–0.172] | **0.172** [0.157–0.172] | **0.172** [0.156–0.172] | **0.172** [0.157–0.172] | **0.172** [0.157–0.172] | **0.172** [0.171–0.172] |
| **Tail unloading slope (N/s)** | **0.000** [-0.24 to +0.31] | **-0.221** [-0.94 to 0.00] | **+0.005** [-0.03 to +0.40] | **-0.236** [-0.98 to 0.00] | **+0.122** [-0.27 to +2.15] | **-0.406** [-1.32 to 0.00] |
| **Tare offset `max_tare_off_z` (N)** | **0.00** [0.00–0.00] (p90=0.30) | **0.00** [0.00–0.00] (p90=0.00) | **0.00** [0.00–0.00] | **0.00** [0.00–0.00] | **0.00** [0.00–0.00] | **0.00** [0.00–0.00] |
| **Single-sensor residual (`==1` finger >= 0.35 N)** | **216 / 1,104 (19.6%)** | — | **5 / 54 (9.3%)** | — | **20 / 37 (54.1%)** | — |
| **Multi-sensor residual (`>=2` fingers >= 0.35 N)** | **888 / 1,104 (80.4%)** | — | **49 / 54 (90.7%)** | — | **17 / 37 (45.9%)** | — |

#### Per-Finger Residual Breakdown by Sensor NAME (`glove_win_02`, Flagged vs Unflagged)

| Named Sensor | Present (IR / OK) | IR `cal_tail3` Median / Mean (N) | OK `cal_tail3` Median / Mean (N) | IR `cal_tail3 >= 0.35 N` | Offending (Max Tail) in IR | Zero-Whole-Ep (IR / OK) | Elevated-Flat (IR / OK) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Middle-Tip`** | 1,104 / 2,342 | **0.817 / 0.884** | 0.067 / 0.239 | 749 (67.8%) | **443** (40.1%) | 6 / 8 | 8 / 2 |
| **`Little-Tip`** | 1,089 / 2,319 | **0.800 / 0.869** | 0.000 / 0.254 | 758 (69.6%) | **339** (30.7%) | 2 / 15 | 17 / 8 |
| **`Ring-Tip`** | 1,097 / 2,160 | **0.600 / 0.739** | 0.000 / 0.213 | 693 (63.2%) | **155** (14.0%) | 5 / 8 | 42 / 14 |
| **`Index-Tip`** | 1,104 / 2,342 | **0.500 / 0.635** | 0.000 / 0.175 | 637 (57.7%) | **166** (15.0%) | **21 / 148** | 34 / 7 |
| **`Thumb-Tip`** | 15 / 23 | **1.033 / 1.144** | 0.267 / 0.300 | 14 (93.3%) | **1** (0.1%) | 0 / 0 | 0 / 0 |

### 1.4 Breakdown by Session / Shift and Date

| Device | Date | Shift / Session ID | Named Sensor Layout | Unique Eps | `GOLD` | `REVIEW` | `REJECTED` | `incomplete_release` | `IR %` | `MOV` | Zero-Whole-Ep | Elev-Flat |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `glove_win_01` | 2026-12-28 | `20261228_glove_win_01` | `Index\|Middle\|Ring\|Little` | 3 | 3 | 0 | 0 | 0 | 0.0% | 0 | 0 | 0 |
| `glove_win_01` | 2026-12-28 | `20261228_glove_win_01` | `Thumb\|Index\|Middle\|Ring` | 130 | 68 | 61 | 1 | 48 | 36.9% | 11 | 14 | 4 |
| `glove_win_01` | 2026-12-28 | `20261228_glove_win_01` | `Thumb\|Middle\|Ring\|Little` *(broken)* | 6 | 0 | 6 | 0 | 6 | **100.0%** | 2 | 0 | 6 |
| `glove_win_02` | 2026-12-28 | `20261228_glove_win_02` | `Index\|Middle\|Little` *(broken)* | 8 | 0 | 8 | 0 | 2 | 25.0% | 8 | 1 | 0 |
| `glove_win_02` | 2026-12-28 | `20261228_glove_win_02` | `Index\|Middle\|Ring\|Little` | 141 | 52 | 89 | 0 | 39 | 27.7% | 60 | 35 | 12 |
| `glove_win_02` | 2026-12-28 | `20261228_glove_win_02` | `Thumb\|Index\|Middle\|Ring` | 38 | 5 | 32 | 1 | 15 | 39.5% | 24 | 9 | 2 |
| `glove_win_02` | 2026-12-29 | `20261229_glove_win_02` | `Index\|Middle\|Little` *(broken)* | 181 | 134 | 46 | 1 | 5 | 2.8% | 39 | 41 | 0 |
| `glove_win_02` | 2026-12-29 | `20261229_glove_win_02` | `Index\|Middle\|Ring\|Little` | 1,231 | 778 | 450 | 3 | 407 | 33.1% | 21 | 36 | 70 |
| `glove_win_02` | 2026-12-30 | `20261230_glove_win_02` | `Index\|Middle\|Ring\|Little` | 1,680 | 1,111 | 562 | 7 | 554 | 33.0% | 9 | 71 | 26 |
| `glove_win_02` | 2026-12-31 | `20261231_glove_win_02` | `Index\|Middle\|Ring\|Little` | 167 | 83 | 81 | 3 | 82 | **49.1%** | 0 | 11 | 8 |
| `glove_win_03` | 2026-12-28 | `20261228_glove_win_03` | `Thumb\|Index\|Middle\|Ring` | 122 | 5 | 115 | 2 | 37 | 30.3% | 106 | 9 | 3 |

### 1.5 What Remains Unknown
1. **Physical origin of the `z == 2 LSB` plateau (strap tension vs elastomer thermal/viscoelastic creep vs GEN4 firmware zero-point shift):** Because no ambient/glove temperature, strap tension, or open-hand inter-episode idle stream is logged between pinches, we cannot separate how much of the `z = 2 LSB` drift comes from velcro strap tightening/flexion vs elastomer creep vs internal GEN4 firmware baseline quantization. Historical note, superseded: the old short pilot mentioned periodic recalibration. The authoritative pilot forbids recalibration. On any warning, stop immediately and call the supervisor.
2. **Exact firmware version on each board:** `calibration_and_sensor_health.firmware_version` was recorded as `"unknown"` on all 3,707 episodes (only `driver_version = "0.1.0"` was logged), so we cannot confirm whether all 3 gloves run identical `ADAPTER_FW02.40` firmware.
3. **Why `glove_win_01` and `glove_win_03` stopped uploading after 2026-12-28:** Their latest uploads are both on 2026-12-28 (`11:07Z` and `10:37Z`); we have no 2026-12-29..31 telemetry from them.
4. **Why `glove_win_02`'s `Index-Tip` was all-zero for 4–13 episode stretches** (`cal_20261228T111907Z_43240286` 4/4, `cal_20261230T105739Z_7cb562f7` 13/21): could be loose FPC connector / intermittent `Index-Tip` hardware OR operator pinching only with Middle/Ring/Little. Step 3 (individual finger contact) in the Short Pilot will settle this definitively.

---

## 2. Quarantine Proposal (Read-Only — Nothing Deleted)

Full episode-level SHA-256 manifest saved to [`quarantine_episodes_manifest.csv`](quarantine_episodes_manifest.csv) and session summary to [`quarantine_proposal.csv`](quarantine_proposal.csv).

| Tier | Action | Scope (Device / Shift / Session / Layout) | Count | Reason |
| :--- | :--- | :--- | ---: | :--- |
| **Q1 — Mandatory Quarantine (Broken Layout)** | Exclude from 4-finger training & eval | `glove_win_02` `20261228_glove_win_02` (`Index\|Middle\|Little`): **8**; `glove_win_02` `20261229_glove_win_02` (`Index\|Middle\|Little`): **181** (incl. 134 legacy `GOLD`); `glove_win_01` `20261228_glove_win_01` (`Thumb\|Middle\|Ring\|Little`): **6** | **195** | Missing mandatory named sensor (`Ring-Tip` on `win_02`; `Index-Tip` on `win_01`). |
| **Q2 — Retain Existing QC Quarantine** | Keep quarantined (`REVIEW` + `REJECTED`); do NOT relax QC | `glove_win_02` verified 4F: `20261228` (`89+33`), `20261229` (`453`), `20261230` (`569`), `20261231` (`84`) = **1,228**; `glove_win_01` `20261228` (`Thumb\|Index\|Middle\|Ring`): **62**; `glove_win_03` `20261228` (`Thumb\|Index\|Middle\|Ring`): **117** | **1,407** | Failed existing unmodified QC (`incomplete_release`, `excessive_movement_artefacts`, `abnormal_sampling_gaps`, `unusable_contact_duration`, `missing_sensor_frames`). |
| **Q3 — Segregate by Sensor Name** | Keep separate from `Index\|Middle\|Ring\|Little` | `glove_win_02` `20261228_glove_win_02` (`Thumb\|Index\|Middle\|Ring` `GOLD`): **5** | **5** | Thumb-first channel ordering on `glove_win_02`; never concatenate by array index with `Index\|Middle\|Ring\|Little`. |
| **Q4 — Quarantine Silent Dead-Channel `GOLD`** | Hold out pending hardware check | `glove_win_02` `20261228` (`9`, `cal_20261228T104722Z_e0baf66e` / `111731Z` / `111907Z`) & `20261230` (`13`, `cal_20261230T105739Z_7cb562f7`) | **22** | `GOLD` episodes with completely zero `Index-Tip` inside persistent dead-`Index-Tip` calibration epochs. |
| **Q5 — Quarantine Drifted-Baseline `GOLD`** | Hold out from clean force-sensitive training | `glove_win_02`: `20261228` (`8`), `20261229` (`305`), `20261230` (`418`), `20261231` (`19`) = **750**; `glove_win_01` `20261228`: **43**; `glove_win_03` `20261228`: **1** | **794** | Legacy `GOLD` episodes with drifted unloaded tail `>= 0.45 N` (`0` hot taxels) or elevated-flat finger that slipped past `0.30 * peak_fz` only because peak force was high. |
| **Q6 — Review Severe-Drift Epoch `GOLD`** | Secondary audit holdout | `glove_win_02`: `20261229` (`14`), `20261230` (`23`) = **37**; `glove_win_01` `20261228`: **1** | **38** | Remaining `GOLD` episodes recorded inside calibration epochs where `>= 60%` of episodes failed `incomplete_release`. |
| **CLEAN_KEEP** | Eligible verified 4-sensor clean `GOLD` | `glove_win_02` (`20261228`: 35, `20261229`: 459, `20261230`: 657, `20261231`: 64) = **1,215**; `glove_win_01` (`20261228`: 27); `glove_win_03` (`20261228`: 4) | **1,246** | Verified 4-sensor layout, `GOLD`, clean unloaded tail `< 0.45 N`, clean calibration epoch. |

### Can Collection Continue on Healthy Devices?
- **Historical statement, superseded.** Collection must not resume on a conditional software result. Physical hardware validation is NONE so far. Do not call glove_win_02 healthy until a physical pilot passes the authoritative 10-15 pinch protocol.
- None of the three gloves (`glove_win_01`, `glove_win_02`, `glove_win_03`) should run a full shift on the currently deployed pre-PR #25 builds: `glove_win_01` and `glove_win_03` are still on **2026-12-28 pre-`fbc738f` builds** (causing `86.9%` movement-artefact rejections on `glove_win_03` and `38.9%` IR on `glove_win_01`), and `glove_win_02` has the **49.1% IR spike on 2026-12-31** plus intermittent `Index-Tip` / `Ring-Tip` cable drops.
- Once PR #25 is merged, rebuilt, and installed on healthy stations (bringing the 4-sensor named pre-shift gate, `SensorHealthMonitor` unbounded drift/stuck-baseline alerts, calibrated-wrench QC, and localized `quality_incomplete_release` guidance), **a glove may resume collection only after it passes the authoritative pilot: 10-15 accepted pinches and stop at 15, at most 3 per specimen, all four named sensors functioning, zero QC failures, complete release on every pinch, and a fresh remote upload check. Stop immediately on any warning and call the supervisor. Never recalibrate. Physical hardware validation is NONE so far, and glove_win_02 is not healthy until a physical pilot passes.** Inspect `glove_win_02`'s `Ring-Tip` and `Index-Tip` FPC connectors and strap tightness before its pilot.

---

## 3. Short Pilot Protocol & Automated Pass/Fail Checker Dry Run

- **Authoritative pilot protocol (Bahasa Indonesia + English):** [`PILOT_PROTOCOL_AUTHORITATIVE_ID_EN.md`](PILOT_PROTOCOL_AUTHORITATIVE_ID_EN.md)
- **Zero-Relaxation Automatic Pass/Fail Checker:** [`pilot_checker.py`](pilot_checker.py) — uses unmodified `paxini_grip.episode_qc.QCConfig` + `evaluate_episode_qc` + `VERIFIED_FOUR_SENSOR_LAYOUTS` (by sensor NAME), requires zero new commands from workers, and verifies remote arrival only by a fresh download of the live Hugging Face revision, newer than the pre-pilot revision. `--remote-snapshot` and `--remote-manifest` always fail.

### Dry-Run Results on Existing Recorded Data (`pilot_checker_dry_run.json`)

**Historical dry run, superseded.** These rows used the old checker, including `min_episodes=5` and a cached snapshot as remote proof. The 6-episode PASS below is not a current pass. The current checker requires 10-15 accepted GOLD pinches and a fresh remote download.

| Dry-Run Case | Input Archive / Slice | Unique Eps | Verdict | Failed Gates | Remote Arrival (`7_remote_ingestion_arrival`) |
| :--- | :--- | ---: | :---: | :--- | :--- |
| `glove_win_01_latest_shift_all` | `shifts/2026-12-28/20261228_glove_win_01_4689a30bad09.zip` | 139 | **FAIL** | `1_named_4_sensor_layout` (3 mixed layouts incl. broken `Thumb\|Mid\|Ring\|Lit`), `2_all_4_sensors_responsive`, `3_open_hand_baseline_and_drift` (100 unloaded-elev starts), `4_existing_qc_zero_failures` (59 QC fails), `5_complete_release` (54 IR) | **PASS** (`139/139` hashes across 8 zips) |
| `glove_win_01_index_middle_ring_little_slice` | Same zip filtered to `Index\|Middle\|Ring\|Little` (`min_ep=3`) | 3 | **FAIL** | `2_all_4_sensors_responsive` (`Index-Tip` had `0` hot taxels), `5_complete_release` (`Ring-Tip` broad 2-LSB tail) | **PASS** (`3/3` hashes) |
| `glove_win_02_20261229_broken_3sensor_missing_ring` | `shifts/2026-12-29/20261229_glove_win_02_f76e6f337064.zip` (`Index\|Middle\|Little`) | 181 | **FAIL** | `1_named_4_sensor_layout` (missing `Ring-Tip`), `2_all_4_sensors_responsive` (41 zero `Index-Tip`), `3_open_hand_baseline_and_drift`, `4_existing_qc_zero_failures` (47 fails), `5_complete_release` (5 IR) | **PASS** (`181/181` hashes across 28 zips) |
| `glove_win_02_20261231_latest_shift` | `shifts/2026-12-31/20261231_glove_win_02_1dcf5d42a6c2.zip` | 167 | **FAIL** | `3_open_hand_baseline_and_drift`, `4_existing_qc_zero_failures`, `5_complete_release` (82 IR) — layout & all-4-responsive PASSED | **PASS** (`167/167` hashes across 19 zips) |
| `glove_win_03_20261228_latest_shift` | `shifts/2026-12-28/20261228_glove_win_03_28753bc4565f.zip` | 122 | **FAIL** | `3_open_hand_baseline_and_drift` (70 unloaded-elev starts), `4_existing_qc_zero_failures` (56 fails), `5_complete_release` (37 IR) — layout & all-4-responsive PASSED | **PASS** (`122/122` hashes across 8 zips) |
| `glove_win_02_20261230_clean_gold_6ep_subset` | 6 genuinely clean real `GOLD` episodes from `20261230_glove_win_02_fec309e1dbe9.zip` | 6 | **PASS** | *(none — all 7 gates PASSED; all 4 named sensors live, tail median `0.10 N`, 0 QC failures)* | **PASS** (`6/6` hashes across 27 zips) |

---

## 4. PR #25 Windows Build Verification (`ed69418d409a6d4ecdf474a090a7ed37d058863b`)

### 4.1 Direct Artifact Access & Platform Constraints (Explicit Disclosure)
- **`gh` CLI is NOT installed** on this Mac (`command not found: gh`), and T3 Code's `ci_logs` tool reported no GitHub credential. Anonymous GitHub REST API requests to download Actions artifacts (`paxini-grip-windows-x64-installer` id `18328691333`, `197,267,911` bytes; `paxini-grip-windows-x64-stage` id `18327974984`, `303,219,729` bytes) return `HTTP 401 Unauthorized`, and job logs (`job 163972831973`) return `HTTP 403 Forbidden`.
- **The Windows `.exe` was NOT executed on this Mac** (macOS `darwin` cannot natively execute Windows x64 PE binaries `PaxiniGrip.exe` / `PaxiniGripCLI.exe`).

### 4.2 Verified Evidence Chain (CI Metadata + `git archive` Packaged Wheel + Scripted Worker Session)
1. **GitHub Actions CI run `52960746968` (verified via public GitHub REST API):**
   - Workflow: **Build & Verify Windows x64 Standalone Installer** on PR #25 (`ws-c/parity-health-incomplete-release`, head `ed69418d409a6d4ecdf474a090a7ed37d058863b`, `mergeable_state = clean`).
   - Job `163972831973` (`Windows x64 Standalone .exe Build & Clean-Env Verification`): **`completed / success`** (`2026-12-31T12:00:50Z` -> `12:11:51Z`).
   - Every critical step succeeded on `windows-latest`:
     - Step 6: `Run full Windows verification gate (policy lint + syntax + CLI + pytest)` (`3m50s`, **success**)
     - Step 7: `Build standalone Windows x64 installer (.exe)` (`3m28s`, **success** — builds non-editable wheel strictly from `git archive HEAD`)
     - Step 8: `Clean-environment silent install, verification & silent uninstall` (`1m40s`, **success** — runs `packaging/windows/verify_windows_installer.py`, which silently installs the `.exe` in a stripped Windows env, checks PE GUI/CUI subsystems, `--version`, `--dry-run`, Collection-Only locks, and in Step `[6/7]` asserts **0 `.py` diffs** between installed `runtime/Lib/site-packages/paxini_grip/**/*.py` and `git archive HEAD`)
     - Steps 10 & 11: Uploaded non-expired artifacts `paxini-grip-windows-x64-installer` (`197.3 MB`, expires `2027-01-30`) and `paxini-grip-windows-x64-stage` (`303.2 MB`, expires `2027-01-07`).
2. **Independent Local Packaged-Wheel Build & Scripted End-to-End Verification (`verify_pr25_packaged_build.py`):**
   - Exported exact `git archive ed69418d409a6d4ecdf474a090a7ed37d058863b`, built `paxini_grip-0.1.0-py3-none-any.whl` (`sha256: d769cbf442a16b6b057636ee9dc3b07ef7009e57f914f9965673f2947af0d5cd`), unpacked it into `pr25_git_archive_stage/unpacked_wheel/`, and verified **58 `.py` files with 0 diffs** vs `git archive ed69418d`.
   - Executed a clean subprocess importing **exclusively** from `unpacked_wheel/paxini_grip` (not the repo checkout) driving real `WorkerModeController`, `HierarchicalCollectionStateMachine`, `NegativeCollectionSession`, `pack_negative_archive`, and simulated app restarts:

| # | PR #25 Fix | Packaged Wheel Code Check | Scripted Worker Session Result (from Unpacked Wheel) |
| :-: | :--- | :---: | :--- |
| **1** | **Persistent specimen touch limit across restarts** | Present (`specimen_identity.py`, `worker_mode.py`: `piece_touch_limit_reached`, durable journal) | **PASS** — 3 accepted touches on `P01`, full worker restart reloaded from disk, 4th pinch refused (`instruction_key = piece_touch_limit_reached`, `total_accepted_touches` remained `3`). |
| **2** | **Correct per-specimen touch counter** | Present (`hud_snapshot().touch_index` / `touches_per_piece`) | **PASS** — HUD progressed `(0,3) -> (1,3) -> (2,3) -> (3,3)`, stayed `(3,3)` after restart and after refused 4th pinch (never `4/3`). |
| **3** | **Negative QC and separate negatives sync** | Present (`negative_collection.py` `evaluate_episode_qc`, `hf_sync.py` `pack_negative_archive`, `push_negative_dataset`, `_validate_negative_remote_path`) | **PASS** — Clean negative packed (`episode_count=1`), `incomplete_release` negative quarantined & excluded (`excluded_quarantine_count=1`, 0 quarantine files in zip), `is_bread=False`, `dataset_partition="negatives"`, validated path `negatives/2026-12-31/20261231_neg_test.zip`, bread count untouched (`3`). |
| **4** | **No stale age-label inheritance** | Present (`MissingSpecimenAgeError`, `"AGE_H is required for new specimen"`) | **PASS** — After recording `P02` at `AGE_H=24`, bare-scanning `P03` refused (`instruction_key = specimen_age_required`) instead of inheriting `24h`. |
| **5** | **Missing-age refusal deactivates previous piece & persists across batch switch / rescan / restart** | Present (`pending_age_required_bag_id`, `unresolved_age_required_bags`, `piece_selection_blocked_age_required`, `_pending_age_required_bag_id`) | **PASS** — Refusal cleared `active_identity()` to `None`; immediate pinch saved nothing on `P02`; batch switch `B -> A` + bare rescan `P03` still refused; app restart + batch `B` + bare rescan `P03` still refused; explicit `BAG=P03|AGE_H=24` resolved refusal and recorded cleanly (`total_accepted_touches = 5`). |

*Note on remaining direct-artifact check:* If YC wants direct byte-level inspection of the downloaded GitHub Actions zip `18327974984` (`paxini-grip-windows-x64-stage`), run `gh auth login` (or download from GitHub Actions run `52960746968` while logged in) and compare `runtime/Lib/site-packages/paxini_grip/` against `ed69418d` (already asserted as 0 diffs in CI job `163972831973` Step 8).

---

## 5. Currently Deployed Build on Worker Laptops (From Latest Shift Metadata)

**Important metadata finding:** Uploaded shift zips (`shift_meta.json`, `pilot_session_policy.json`, `*_meta.json`) record `software_version = "0.1.0"`, `driver_version = "0.1.0"`, `schema_version = "2.0.0"`, `model_version = "v0_initial"`, and `firmware_version = "unknown"` — they do **NOT** stamp `git_commit` or `build_id` into uploaded shift metadata (unlike `BUILD_INFO.json` inside the Windows install directory). However, exact behavioral and schema fingerprints identify the deployed commit range per device:

| Device | Latest Uploaded Shift Zip | Latest Upload (`packed_at_utc`) | Latest Episode Timestamp | Recorded Metadata (`software_version` / `schema_version` / `model_version`) | Behavioral & Schema Build Fingerprint | Deployed Build Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`glove_win_01`** | `shifts/2026-12-28/20261228_glove_win_01_4689a30bad09.zip` | `2026-12-28T11:07:03.203+00:00` | `2026-12-28T10:57:20.682+00:00` | `0.1.0` / `2.0.0` / `v0_initial` (no `git_commit` / `build_id`) | Un-namespaced `B20261228-*` batches; `stored_max_jerk` up to `600.0 N/s` (pre-`fbc738f`); no `used_calibrated_qc_wrench` | **2026-12-28 pre-`fbc738f` build** (pre-`b9afec2`, **NOT PR #25**). |
| **`glove_win_02`** | `shifts/2026-12-31/20261231_glove_win_02_1dcf5d42a6c2.zip` | `2026-12-31T02:54:35.697+00:00` | `2026-12-31T02:54:31.638+00:00` | `0.1.0` / `2.0.0` / `v0_initial` (no `git_commit` / `build_id`) | Upgraded mid-`2026-12-29` (`~05:08Z`): switched from `B20261228-*` (`49.2%` `MOV`, jerk up to `4,300 N/s`) to **`B20261229-LAPTOPV2-*`** (`b9afec2` / `24f2056`) and `0.0%` `MOV` on `2026-12-31` (`max_jerk = 91.0 N/s` -> exact `fbc738f` 91 Hz floor). Zero PR #25 fields (`used_calibrated_qc_wrench` absent on all 167 eps; no `toko-bungkus` IDs or `negatives/`). | **`master` build from 2026-12-29/30 (`>= b9afec2`, likely `64db5d4`)** (**NOT PR #25**). |
| **`glove_win_03`** | `shifts/2026-12-28/20261228_glove_win_03_28753bc4565f.zip` | `2026-12-28T10:37:09.184+00:00` | `2026-12-28T10:15:18.666+00:00` | `0.1.0` / `2.0.0` / `v0_initial` (no `git_commit` / `build_id`) | Un-namespaced `B20261228-SOFT-FRESH`; **`86.9%` (`106/122`) `excessive_movement_artefacts`** with `stored_max_jerk` up to `3,200 N/s` (pre-`fbc738f`); no `used_calibrated_qc_wrench` | **2026-12-28 pre-`fbc738f` build** (pre-`b9afec2`, **NOT PR #25**). |

---

## 6. Exact Steps for YC to Deploy PR #25 onto Worker Laptops

Based strictly on `.github/workflows/build-windows-installer.yml`, `packaging/windows/paxini_grip.iss`, `packaging/windows/build_standalone_windows.py`, and `packaging/windows/ADMIN_PROVISIONING.md` (note: this repo currently has `0` GitHub Releases and builds installers via GitHub Actions artifacts):

1. **Merge PR #25 into `master`** (do NOT merge before YC is ready):
   - Do not merge. If YC later approves a merge, use the current PR #25 head, not ed69418.
   - Merging to `master` automatically triggers `.github/workflows/build-windows-installer.yml` (`on: push: branches: [master]`) on `windows-latest`.
2. **Wait for the `master` workflow run to succeed & download the built artifacts:**
   - Open GitHub Actions -> **Build & Verify Windows x64 Standalone Installer** for the new `master` merge commit `<sha7>`.
   - Confirm job `Windows x64 Standalone .exe Build & Clean-Env Verification` is green (includes `verify_repo.py`, Inno Setup build, and `verify_windows_installer.py` with 0 `.py` diffs).
   - Download artifact **`paxini-grip-windows-x64-installer`** containing:
     - `Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe`
     - `SHA256SUMS.txt`
     - `BUILD_INFO.json`
   - *(Optional, only if doing a local/private Inno Setup repack with bundled `seed_config` per commit `b5dd9f2`/`62d0e53`: download `paxini-grip-windows-x64-stage` instead and repack via `ISCC.exe` with `packaging/windows/paxini_grip.iss`.)*
3. **Verify checksum before distributing to worker laptops (PowerShell):**
   ```powershell
   Get-FileHash .\Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe -Algorithm SHA256
   Get-Content .\SHA256SUMS.txt
   ```
4. **Install / Upgrade on each Windows worker laptop (`glove_win_01`, `glove_win_02`, `glove_win_03`):**
   - Close any running Paxini Grip window (the Inno Setup installer `PrepareToInstall` also automatically kills `pythonw.exe`/`rerun.exe` and silently uninstalls the prior version while **preserving** `%LOCALAPPDATA%\PaxiniGrip\` shifts, config, and language prefs).
   - Double-click **`Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe`** (zero UAC admin prompt, installs to `%LOCALAPPDATA%\Programs\Paxini Grip`), or run silently:
     ```powershell
     .\Paxini-Grip-Setup-0.1.0-<sha7>-win64.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
     ```
5. **Verify installed build SHA & station config on each laptop (PowerShell):**
   ```powershell
   $PXG = "$env:LOCALAPPDATA\Programs\Paxini Grip\PaxiniGripCLI.exe"
   & $PXG --version          # Must match 0.1.0-<sha7> from master merge
   & $PXG --dry-run          # Confirm ok:true, collection_only_enforced:true, Gen-3 SHA
   & $PXG worker-status --no-sync
   ```
   - Ensure each station's provisioned `expected_fingers` matches its physical 4-sensor glove layout (and if any laptop was still on legacy `0.1.0-209ee3b` repo config, re-run `provision-worker` per `ADMIN_PROVISIONING.md` Section 6 with `--dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz`).
6. **Run the authoritative 10-15 accepted-pinch pilot + `pilot_checker.py` gate BEFORE starting a full shift:**
   - Forward the authoritative protocol in [`PILOT_PROTOCOL_AUTHORITATIVE_ID_EN.md`](PILOT_PROTOCOL_AUTHORITATIVE_ID_EN.md) to workers.
   - Run `pilot_checker.py` on the uploaded pilot shift zip; authorize the full shift **only** when `verdict == "PASS"`.
