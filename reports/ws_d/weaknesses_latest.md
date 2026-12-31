# Weaknesses Summary — bakery_tacnet_v2.npz (paxini_tacnet_v2_gen5) (PROVISIONAL)

> **Split Status:** `PROVISIONAL` | **Split Manifest:** `provisional_specimen_seed42_5add710ff1` (`test`) | **Primary View:** `4f` | **Generated:** `2026-12-31T08:34:06Z`

> **PROVISIONAL NOTICE:** All metrics below are computed on PROVISIONAL grouped splits pending WS-B's final corrected splits and frozen final holdout.

> **Note:** Frozen Gen 5 checkpoint (bakery_tacnet_v2.npz) was previously trained on 2039 episodes from earlier snapshots of YiChuLau/paxini-paper-bag-tactile-91hz; scores on overlapping historical episodes reflect partially in-sample performance until WS-B isolates strictly prospective held-out specimens.
> **Note:** Zero real 2-finger (n_fingers == 2) episodes exist in the eligible 6-class bakery dataset; `real_2f` is reported explicitly as unavailable (n=0).

## 1. Weakest Joint 6-Class Categories (Ranked by F1 / Recall)

| Rank | Class (`sku|freshness`) | F1 | Recall | Precision | Support |
| :---: | :--- | :---: | :---: | :---: | ---: |
| 1 | `soft_bun|verified_fresh` | 80.5% | 67.4% | 100.0% | 92 |
| 2 | `white_sandwich_bread|verified_stale` | 91.9% | 100.0% | 85.1% | 57 |
| 3 | `white_sandwich_bread|verified_fresh` | 94.5% | 100.0% | 89.5% | 60 |
| 4 | `soft_bun|verified_stale` | 96.2% | 100.0% | 92.6% | 50 |
| 5 | `croissant|verified_fresh` | 96.4% | 100.0% | 93.0% | 80 |
| 6 | `croissant|verified_stale` | 98.2% | 100.0% | 96.4% | 80 |

## 2. Weakest Known-SKU Freshness Conditions

| SKU | Freshness Acc | Macro-F1 | ECE | Support |
| :--- | :---: | :---: | :---: | ---: |
| `soft_bun` | 88.7% | 88.3% | 0.0527 | 142 |
| `croissant` | 100.0% | 100.0% | 0.0140 | 160 |
| `white_sandwich_bread` | 100.0% | 100.0% | 0.0148 | 117 |

## 3. Top Confusion Pairs (Joint 6-Class)

| True Class | Predicted As | Errors | Share of True Class |
| :--- | :--- | ---: | :---: |
| `soft_bun|verified_fresh` | `white_sandwich_bread|verified_stale` | 10 / 92 | 10.9% |
| `soft_bun|verified_fresh` | `white_sandwich_bread|verified_fresh` | 7 / 92 | 7.6% |
| `soft_bun|verified_fresh` | `croissant|verified_fresh` | 6 / 92 | 6.5% |
| `soft_bun|verified_fresh` | `soft_bun|verified_stale` | 4 / 92 | 4.3% |
| `soft_bun|verified_fresh` | `croissant|verified_stale` | 3 / 92 | 3.3% |

## 4. 4-Finger → 2-Finger Degradation Gaps

| 2-Finger Condition | N | Δ Joint Acc vs 4F | Δ Macro-F1 vs 4F | Worst Per-Class F1 Drop |
| :--- | ---: | :---: | :---: | :--- |
| `sim_2f_strongest` | 447 | +1.1 pp | +1.4 pp | `croissant|verified_fresh` (-2.3 pp) |
| `sim_2f_index_middle` | 447 | -12.3 pp | -12.2 pp | `croissant|verified_stale` (-16.2 pp) |
| `real_2f` | 0 | — | — | _No real 2-finger (n_fingers == 2) observations present in this split._ |

## 5. Calibration, High-Confidence Errors & OOD False Alarms

- **Joint 6-Class ECE:** `0.07369` | **NLL:** `0.26499` | **Brier:** `0.10011`
- **High-Confidence Errors (conf ≥ 80%):** `6/388` (1.6% conditional; 1.4% of all episodes)
- **High-Confidence Errors (conf ≥ 90%):** `4/342` (1.2% conditional; 0.9% of all episodes)
- **OOD False Alarm Hotspots (In-Distribution):** `soft_bun|verified_fresh` (2.2%)

## 6. Weakest Sessions / Devices (n ≥ 5)

- Session `20261231_glove_win_02`: 35.3% joint acc (n=17)
- Session `20261230_glove_win_02`: 91.8% joint acc (n=233)
- Session `20261228_glove_win_01`: 100.0% joint acc (n=16)
- Session `20261228_glove_win_02`: 100.0% joint acc (n=10)
- Session `20261229_glove_win_02`: 100.0% joint acc (n=142)
- Device `glove_win_02`: 92.5% joint acc (n=402)
- Device `glove_win_01`: 100.0% joint acc (n=16)

## 7. Recommended Next-Wave Collection Priorities (For WS-C)

1. **Targeted class reinforcement:** Prioritize fresh physical specimens for `soft_bun|verified_fresh`, `white_sandwich_bread|verified_stale`.
2. **Disambiguate top confusion pair:** Collect paired pinches separating `soft_bun|verified_fresh` vs `white_sandwich_bread|verified_stale` across multiple operators and grip forces.
3. **Collect real 2-finger observations:** Zero native 2-finger episodes currently exist in the 6-class bakery dataset; real 2F validation data is required to validate simulated 2F performance.
