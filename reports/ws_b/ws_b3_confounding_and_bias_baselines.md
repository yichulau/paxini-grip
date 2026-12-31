# PaXini-Grip WS-B3 — Confounding & Dataset Bias Baselines

- **Generated (UTC):** `2026-12-31T09:01:27+00:00`
- **HF Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Dec 29–31 Device Concentration:** **`97 / 97` shifts (`100.0%`)** and **`2,106 / 2,106` GOLD episodes (`100.0%`)** came from a single device (`glove_win_02`). Overall `glove_win_02` accounts for `96.61%` of all GOLD recordings.

## 1. Non-Tactile Confounder Association Strength (All `2,239` GOLD Episodes)

| Confounder | Levels | vs 6-Class Cramér's V | vs 6-Class NMI | vs 6-Class Purity | vs 3-SKU Purity | vs Freshness Purity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `device_id` | `3` | `0.227` | `0.071` | `22.6%` | `38.7%` | `51.9%` |
| `collection_date` | `4` | `0.325` | `0.115` | `24.7%` | `42.5%` | `56.3%` |
| `finger_set` | `3` | `0.422` | `0.172` | `28.1%` | `44.3%` | `57.9%` |
| `session_id` | `6` | `0.285` | `0.130` | `26.8%` | `44.7%` | `56.3%` |
| `calibration_id` | `110` | `0.984` | `0.694` | `98.5%` | `99.2%` | `98.7%` |
| `batch_id` | `14` | `1.000` | `0.839` | `100.0%` | `100.0%` | `100.0%` |

## 2. Resting Pre-Contact Baseline Offset Drift by Date (Raw Wrench, Zero Contact)

| Date | GOLD `n` | First-3-Frame Median `Fz` (N) | First-3-Frame p95 `Fz` (N) | Min-Frame Median `Fz` (N) | Last-3-Frame Median `Fz` (N) | First-3-Frame Median `|Fxy|` (N) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-12-28` | `133` | `+0.450` | `+0.863` | `+0.150` | `+0.167` | `0.747` |
| `2026-12-29` | `912` | `+0.525` | `+1.083` | `+0.100` | `+0.125` | `0.817` |
| `2026-12-30` | `1,111` | `+0.500` | `+1.200` | `+0.100` | `+0.117` | `0.826` |
| `2026-12-31` | `83` | `+0.625` | `+1.231` | `+0.025` | `+0.025` | `0.818` |

## 3. Shortcut & Confounder Baselines: Specimen-ID 5-Fold CV vs Strict Batch-Disjoint (R1 → R2)

*(Demonstrates how severely specimen-ID-only CV inflates accuracy via calibration, wall-clock proximity, and resting baseline-offset shortcuts — and how cleanly accuracy collapses on unseen batches.)*

| Baseline Feature Set (Zero or Minimal Tactile Physics) | Spec-ID 5F CV (All 6-Cls) | Spec-ID 5F CV (Clean 4-Cls) | Strict Batch-Disjoint (4-Cls R1→R2) | Delta (Batch − Spec-ID) | Manifest A 6-Cls (Train→Holdout) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `majority_class` | `20.5%` | `27.7%` | **`24.6%`** | `-3.0 pp` | `21.6%` |
| `metadata_calibration_id_only` | `98.1%` | `97.4%` | **`24.6%`** | `-72.7 pp` | `38.0%` |
| `metadata_timestamp_1nn` | `100.0%` | `99.9%` | **`25.9%`** | `-74.0 pp` | `9.8%` |
| `metadata_date_device_fingerset` | `32.1%` | `32.8%` | **`24.6%`** | `-8.2 pp` | `8.2%` |
| `resting_baseline_wrench_12` | `66.1%` | `71.8%` | **`23.2%`** | `-48.6 pp` | `23.2%` |
| `resting_baseline_taxel_stats_36` | `68.4%` | `73.0%` | **`23.0%`** | `-50.0 pp` | `21.1%` |
| `resting_baseline_taxel_fz_340` | `73.6%` | `82.8%` | **`13.8%`** | `-69.0 pp` | `11.6%` |
| `scalar_peak_fz_only` | `25.5%` | `34.5%` | **`15.4%`** | `-19.1 pp` | `10.2%` |
| `protocol_timing_only` | `22.2%` | `31.6%` | **`21.4%`** | `-10.2 pp` | `16.8%` |
| `load_cell_fz_curve_64` | `37.6%` | `48.5%` | **`21.8%`** | `-26.7 pp` | `16.1%` |
| `physics_28_unmasked_rf` | `57.3%` | `65.2%` | **`23.4%`** | `-41.8 pp` | `23.9%` |
| `physics_24_collector_masked_rf` | `54.3%` | `64.3%` | **`22.4%`** | `-41.9 pp` | `23.6%` |
| `physics_36_with_spatial_masked_rf` | `57.4%` | `65.7%` | **`23.4%`** | `-42.3 pp` | `25.7%` |

