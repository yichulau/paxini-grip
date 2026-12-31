# Four-Finger to Two-Finger Domain Bridging Analysis (WS-D Train + Independent Val)

- **Generated UTC:** `2026-12-31T14:15:11.722776+00:00`
- **Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Split Manifest SHA-256:** `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`
- **Splits Analyzed:** `train, independent_val` (`n = 1365` episodes; `{'independent_val': 475, 'train': 890}`)
- **Paired 4F + Derived 2F Views Verified:** `1365` (all 4 original channels preserved; Index+Middle derived strictly by sensor name; derived views flagged `is_derived=True` and never counted as independent specimens)
- **Measured I/O Audit:** `49` zip archives opened across `['2026-12-29', '2026-12-30']`; `27672` NPZ members hashed for SHA guard; `968` holdout SHA matches skipped prior to analysis; **`holdout_episodes_analyzed = 0`** (out of `440` locked holdout SHAs); `hard_surface_path_matches_opened = 0`.
- **Real Native 2F Episodes Currently Available:** **`n = 0`**

## 1. Per-Sensor Normal Force Share & Signed vs Absolute Shear (Baseline-Subtracted Active Contact)

> **Coordinate-frame note:** Each fingertip's signed `Fx`/`Fy` shear vector is reported in **that sensor's own local dome frame** (after `apply_shortcut_defences` resting-baseline subtraction). Cross-finger signed shear cancellation therefore reflects **both opposing grip biomechanics and per-finger dome mounting geometry**.

| Sensor | N | Fz Share (mean +/- std) | Peak Fz N (mean) | Signed Fx N (mean +/- std) | Abs \|Fx\| N (mean) | Signed Fy N (mean) | Mean \|\|Fxy\|\| N | Shear/Normal (\|Fxy\|/Fz) |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Index-Tip` | 1365 | 0.132 +/- 0.128 | 1.04 | +0.467 +/- 1.163 | 0.893 | +0.195 | 1.069 | 1.832 |
| `Middle-Tip` | 1365 | 0.445 +/- 0.175 | 3.22 | -2.834 +/- 1.872 | 2.948 | -1.232 | 3.324 | 1.901 |
| `Ring-Tip` | 1365 | 0.204 +/- 0.128 | 1.39 | +0.824 +/- 1.548 | 1.470 | +0.315 | 1.654 | 1.960 |
| `Little-Tip` | 1365 | 0.218 +/- 0.128 | 1.56 | +1.360 +/- 1.529 | 1.811 | +0.070 | 1.956 | 2.256 |

## 2. Signed vs Absolute Shear Cancellation (4F Aggregate vs Index+Middle Subset)

Because signed `Fx`/`Fy` are summed across sensors in each sensor's local dome frame, the cancellation percentages below capture **combined mounting-geometry opposition and multi-finger grip opposition**.

| View | Mean \|\|Sum Fxy\|\| (N) | Mean Sum \|\|Fxy\|\| (N) | Total Fxy Cancellation % | Fx Cancellation % | Fy Cancellation % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **4F Full Aggregate** | 3.431 | 8.002 | **56.0%** | **58.8%** | 48.1% |
| **Derived 2F (Index+Middle)** | 3.231 | 4.393 | **27.1%** | **27.8%** | 26.8% |

## 3. Index-Tip vs Middle-Tip Contact Timing & Middle Dominance

- **Index+Middle share of total 4F normal force:** `57.8% +/- 17.3%` (other fingers carry `42.2%`)
- **Middle-Tip share within Index+Middle:** `77.1% +/- 20.7%` (vs Index `22.8%`)
- **Onset lag (`t_onset_index - t_onset_middle`):** mean `+0.061 s` (median `+0.015 s`); Middle leads onset in **`50.9%`** of episodes
- **Peak-force lag (`t_peak_index - t_peak_middle`):** mean `-0.196 s`
- **Index & Middle simultaneous contact overlap:** `54.8%`

## 4. Index & Middle Behavior When Other Fingers (Little-Tip/Ring-Tip (0 Thumb-Tip episodes in analyzed splits)) Are Unloaded vs Loaded

### 4a. Within-Episode Frame Conditioning (Index/Middle Active Frames)
Episodes with >=3 frames in BOTH states: **`n = 661`**

| Metric (on I/M active frames) | Other Fingers Unloaded (<0.35 N) | Other Fingers Loaded (>=0.35 N) | Delta (Loaded - Unloaded) |
| :--- | ---: | ---: | ---: |
| Index-Tip Mean Fz (N) | +0.360 | +0.694 | +0.334 |
| Middle-Tip Mean Fz (N) | +0.990 | +2.532 | +1.541 |
| Index-Tip Mean ||Fxy|| (N) | +0.647 | +1.247 | +0.600 |
| Middle-Tip Mean ||Fxy|| (N) | +2.133 | +3.512 | +1.379 |
| Index-Tip Signed Fx (N) | +0.057 | +0.563 | +0.506 |
| Middle-Tip Signed Fx (N) | -1.824 | -2.946 | -1.122 |
| Index-Tip Shear/Normal (||Fxy||/Fz) | +2.414 | +3.018 | +0.604 |
| Middle-Tip Shear/Normal (||Fxy||/Fz) | +2.493 | +1.910 | -0.583 |
| Middle Share within I+M | +0.751 | +0.779 | +0.028 |

### 4b. Across-Episode Conditioning (Bottom Quartile Q1 vs Top Quartile Q4 of Other-Finger Fz Share)
- Low other-finger load Q1 (`other_fz_share <= 0.304`, `n = 342`) vs High other-finger load Q4 (`other_fz_share >= 0.528`, `n = 342`)

| Metric | Low Other-Finger Load (Q1) | High Other-Finger Load (Q4) | Delta (Q4 - Q1) |
| :--- | ---: | ---: | ---: |
| Other Fingers Fz Share | +0.212 | +0.652 | +0.440 |
| Index-Tip Peak Fz (N) | +1.512 | +0.658 | -0.853 |
| Middle-Tip Peak Fz (N) | +4.710 | +1.718 | -2.992 |
| Index-Tip Signed Fx (N) | +0.702 | +0.368 | -0.334 |
| Middle-Tip Signed Fx (N) | -2.735 | -2.154 | +0.581 |
| Index-Tip Mean ||Fxy|| (N) | +1.615 | +0.685 | -0.930 |
| Middle-Tip Mean ||Fxy|| (N) | +3.407 | +2.543 | -0.864 |
| Index-Tip Shear/Normal | +2.099 | +1.841 | -0.258 |
| Middle-Tip Shear/Normal | +1.411 | +2.478 | +1.067 |
| Middle Share within I+M | +0.754 | +0.757 | +0.004 |
| I+M Fx Cancellation Frac | +0.345 | +0.261 | -0.084 |
| 4F Fx Cancellation Frac | +0.534 | +0.571 | +0.037 |

## 5. Honest Epistemic Limits (0 Real Native 2F Episodes Today)

### What CAN be concluded from existing 4F WS-D data
- Exact within-4F per-sensor force share, Middle dominance, and Index/Middle onset lead/lag.
- Combined mounting-geometry and biomechanical signed vs absolute tangential shear cancellation across 4F vs I+M local sensor frames.
- How Index-Tip and Middle-Tip force, signed shear, and shear-to-normal ratio shift inside 4F pinches when Little-Tip/Ring-Tip are loaded vs unloaded (0 Thumb-Tip episodes present in analyzed splits).

### What CANNOT be concluded until YC's `native_2f` data arrives
- True native-2F vs derived-2F distribution shift (KS, Wasserstein-1, domain classifier AUC).
- Biomechanical posture change when YC holds bread using only Index+Middle without Ring/Little support or with an uninstrumented opposing Thumb.
- Device-level calibration, dome mounting, and baseline offset differences on YC's separate MacBook 2-sensor board.
- Whether models trained on 4F+derived-2F generalize without domain adaptation to real native_2f bread & negative pinches.

## 6. Concrete Native-vs-Derived Comparison Plan & Confounding Control

Once YC collects live `native_2f` recordings under `data/native_2f_collection/`, run:
```bash
.venv/bin/python scripts/compare_native_vs_derived_2f.py \
    --native-manifest data/native_2f_collection/collection/manifest.json \
    --hf-snapshot ~/.cache/paxini-hf-shared/datasets--YiChuLau--paxini-paper-bag-tactile-91hz/snapshots/f5e872b406ffda029930e7fd7c828658adadd386 \
    --out-dir reports/domain_bridging/native_vs_derived
```
This script refuses `split_role=eval` manifests, excludes any non-live/replay/voided episodes (reporting exact exclusion counts), computes matched per-sensor features strictly by name (`Index-Tip`, `Middle-Tip`), per-feature KS / Wasserstein-1 / Cohen's d distances (overall and per bread class), and specimen-grouped CV domain classifier ROC-AUC (`LogisticRegression` + `HistGradientBoostingClassifier`, gated by a minimum-n guard of >=5 unique specimens per domain).

### Confounding Note & Proposed '2F Grip on the 4F Glove' Control
- **Confounding:** YC's `native_2f` dataset differs from WS-D `derived_2f_from_4f` simultaneously by **hardware device**, **calibration/collection date**, and **operator** — not only by 2F vs 4F grip mechanics.
- **Disentangling control:** Collect a paired **'2F grip on the 4F glove' control** (same 4F glove, same session/calibration, same operator, pinching matched bread specimens using ONLY Index+Middle with Ring/Little held off the bread vs normal 4F grip). Comparing `4F-glove 2F-grip` vs `4F-glove derived-2F` isolates pure grip-biomechanics shift, while comparing `4F-glove 2F-grip` vs `YC native_2f` isolates device/operator/date shift.
