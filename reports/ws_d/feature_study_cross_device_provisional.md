# WS-D4 Mechanical Feature Study & Cross-Device/Operator Generalisation (PROVISIONAL)

- **Generated UTC:** `2026-12-31T08:40:16+00:00`
- **Dataset SHA-256:** `926103f722b5b7ff99b33a25d997d961df558a07ee8f9026c49b1e84eafd38b1`
- **Split Status:** **PROVISIONAL** (pending WS-B final corrected grouped splits)

> **PROVISIONAL NOTICE:** All numbers below are **PROVISIONAL** until WS-B's corrected grouped splits are merged. Frozen Gen 5 checkpoint scores on historical sessions reflect partially in-sample training overlap.

## 1. Top Discriminative Mechanical Features (4F Held-Out Permutation Importance)

| Rank | Feature | Physical Family | Joint 6-Cls ΔF1 | Blind 3-SKU ΔF1 | Blind Fresh ΔF1 | Stale vs Fresh Cohen's d | 4F↔2F(Idx+Mid) r |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `peak_kpa_per_n` | `stiffness_compliance` | +0.0979 | +0.0901 | +0.0687 | -0.17 | 0.791 |
| 2 | `shear_ratio_mu_max` | `tangential_shear_friction` | +0.0397 | +0.0264 | +0.0100 | -0.19 | 0.820 |
| 3 | `peak_compliance_mm2_per_n` | `stiffness_compliance` | +0.0194 | +0.0105 | +0.0326 | -0.53 | 0.697 |
| 4 | `spatial_top5_taxel_share` | `contact_area_spatial_dome` | +0.0172 | +0.0044 | -0.0073 | +0.20 | 0.464 |
| 5 | `spatial_crackle_map_mean` | `crust_crackle` | +0.0167 | +0.0133 | +0.0040 | -0.39 | 0.549 |
| 6 | `spatial_shear_map_mean` | `tangential_shear_friction` | +0.0152 | +0.0124 | +0.0341 | -0.40 | 0.556 |
| 7 | `active_taxel_frac_peak` | `contact_area_spatial_dome` | +0.0124 | +0.0139 | -0.0063 | -0.25 | 0.572 |
| 8 | `early_compliance_mm2_per_n` | `stiffness_compliance` | +0.0090 | +0.0020 | -0.0013 | -0.23 | 0.454 |
| 9 | `spatial_crackle_map_max` | `crust_crackle` | +0.0089 | +0.0035 | -0.0071 | -0.13 | 0.511 |
| 10 | `finger_force_cv` | `multifinger_temporal_dynamics` | +0.0051 | +0.0034 | +0.0177 | -0.14 | 0.443 |
| 11 | `spatial_hysteresis_l1` | `hysteresis_relaxation` | +0.0047 | +0.0121 | +0.0019 | -0.30 | 0.491 |
| 12 | `spatial_roughness_mean` | `contact_area_spatial_dome` | +0.0039 | -0.0041 | +0.0057 | +0.39 | 0.657 |
| 13 | `duration_s` | `multifinger_temporal_dynamics` | +0.0037 | +0.0239 | -0.0033 | -0.11 | 0.976 |
| 14 | `crackle_drops_mean` | `crust_crackle` | +0.0028 | -0.0070 | -0.0052 | -0.07 | 0.651 |
| 15 | `yuan_comp_ratio_60` | `stiffness_compliance` | +0.0016 | +0.0012 | -0.0058 | -0.06 | 0.414 |

## 2. Top Physical Drivers of Freshness Per Bread SKU

- **`croissant`** (HGBDT test macro-F1=76.8%): `yuan_comp_ratio_40` (ΔF1=+0.053, d=+0.35), `peak_kpa_per_n` (ΔF1=+0.036, d=-0.24), `finger_force_cv` (ΔF1=+0.034, d=-0.47), `spatial_roughness_mean` (ΔF1=+0.027, d=+0.04), `shear_ratio_mu_max` (ΔF1=+0.023, d=-0.06)
- **`soft_bun`** (HGBDT test macro-F1=85.0%): `peak_compliance_mm2_per_n` (ΔF1=+0.103, d=-1.03), `duration_s` (ΔF1=+0.060, d=-0.36), `spatial_crackle_map_max` (ΔF1=+0.047, d=-0.05), `spatial_hysteresis_l1` (ΔF1=+0.047, d=-0.66), `peak_kpa_per_n` (ΔF1=+0.042, d=-0.47)
- **`white_sandwich_bread`** (HGBDT test macro-F1=71.4%): `shear_ratio_mu_mean` (ΔF1=+0.022, d=-0.58), `spatial_cross_finger_disagree` (ΔF1=+0.022, d=-0.22), `yuan_comp_ratio_100` (ΔF1=+0.021, d=-0.39), `shear_ratio_mu_max` (ΔF1=+0.020, d=-0.36), `peak_compliance_mm2_per_n` (ΔF1=+0.017, d=-0.53)

## 3. Physical Feature-Family Ablation (4F vs Sim-2F Index+Middle)

| Physical Family (#feats) | 4F Only Acc / F1 | 4F Drop ΔAcc / ΔF1 | Sim-2F(Idx+Mid) Only Acc / F1 | Sim-2F Drop ΔAcc / ΔF1 |
| :--- | :---: | :---: | :---: | :---: |
| `stiffness_compliance` (9) | 44.9% / 43.4% | -2.9 / -2.2 pp | 39.1% / 38.3% | -5.1 / -5.3 pp |
| `crust_crackle` (5) | 27.0% / 25.2% | -0.5 / +0.0 pp | 23.5% / 22.8% | -1.3 / -1.5 pp |
| `hysteresis_relaxation` (4) | 24.3% / 22.2% | +1.9 / +2.1 pp | 22.6% / 22.1% | -1.8 / -1.5 pp |
| `contact_area_spatial_dome` (9) | 39.4% / 39.0% | +2.1 / +2.7 pp | 39.6% / 39.3% | -1.1 / -0.9 pp |
| `tangential_shear_friction` (5) | 37.7% / 37.3% | +2.9 / +2.8 pp | 32.2% / 32.1% | +0.0 / -0.5 pp |
| `multifinger_temporal_dynamics` (8) | 33.2% / 32.1% | -0.2 / +0.3 pp | 34.9% / 34.0% | -2.5 / -2.4 pp |

## 4. Device / Operator & Session Metadata Audit

| Device ID | Episodes | Unique Specimens | Classes Covered | Dates | Finger Configurations |
| :--- | ---: | ---: | :---: | :--- | :--- |
| `glove_win_01` | 71 | 71 | 4/6 | 2026-12-28 | Index-Tip+Middle-Tip+Ring-Tip+Little-Tip (3), Thumb-Tip+Index-Tip+Middle-Tip+Ring-Tip (68) |
| `glove_win_02` | 2163 | 2155 | 6/6 | 2026-12-28, 2026-12-29, 2026-12-30, 2026-12-31 | Index-Tip+Middle-Tip+Little-Tip (134), Index-Tip+Middle-Tip+Ring-Tip+Little-Tip (2024), Thumb-Tip+Index-Tip+Middle-Tip+Ring-Tip (5) |
| `glove_win_03` | 5 | 5 | 1/6 | 2026-12-28 | Thumb-Tip+Index-Tip+Middle-Tip+Ring-Tip (5) |

## 5. Leave-One-Device-Out (LODO) Generalisation (PROVISIONAL)

| View | Model | Pooled 6-Cls Acc | Pooled Macro-F1 | Unweighted Device Mean Acc | Min / Max Device Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `4f` | `classical_hist_gbdt` | 9.2% | 6.8% | 23.5% | 7.0% / 40.0% |
| `4f` | `classical_random_forest` | 14.5% | 11.0% | 35.6% | 11.3% / 60.0% |
| `4f` | `classical_logreg_l2` | 17.1% | 22.2% | 18.4% | 16.9% / 20.0% |
| `4f` | `frozen_gen5_tacnet_v2` | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% |
| `sim_2f_index_middle` | `classical_hist_gbdt` | 13.2% | 13.8% | 16.3% | 12.7% / 20.0% |
| `sim_2f_index_middle` | `classical_random_forest` | 13.2% | 18.3% | 16.3% | 12.7% / 20.0% |
| `sim_2f_index_middle` | `classical_logreg_l2` | 15.8% | 13.5% | 8.5% | 0.0% / 16.9% |
| `sim_2f_index_middle` | `frozen_gen5_tacnet_v2` | 72.4% | 73.8% | 75.9% | 71.8% / 80.0% |

### Per-Device LODO Detail (`classical_hist_gbdt`, 4F)

| Held-Out Device | N Test | Classes in Device | Joint 6-Cls Acc | Blind Fresh Acc | Known-SKU Fresh Acc |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `glove_win_01` | 71 | 4/6 | 7.0% | 71.8% | 50.7% |
| `glove_win_03` | 5 | 1/6 | 40.0% | 80.0% | 80.0% |

## 6. Leave-One-Session-Out (LOSO) Generalisation (PROVISIONAL, 6 Sessions)

| View | Model | Pooled 6-Cls Acc | Pooled Macro-F1 | Unweighted Session Mean Acc | Min / Max Session Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `4f` | `classical_hist_gbdt` | 15.8% | 12.1% | 30.2% | 7.0% / 59.0% |
| `4f` | `classical_random_forest` | 17.3% | 12.3% | 34.9% | 11.3% / 63.9% |
| `4f` | `classical_logreg_l2` | 15.1% | 14.3% | 25.3% | 8.6% / 57.8% |
| `4f` | `frozen_gen5_tacnet_v2` | 93.7% | 93.9% | 90.0% | 48.2% / 100.0% |
| `sim_2f_index_middle` | `classical_hist_gbdt` | 20.0% | 18.2% | 26.3% | 12.7% / 47.4% |
| `sim_2f_index_middle` | `classical_random_forest` | 21.7% | 19.1% | 29.7% | 12.7% / 55.4% |
| `sim_2f_index_middle` | `classical_logreg_l2` | 18.4% | 18.9% | 22.5% | 0.0% / 43.9% |
| `sim_2f_index_middle` | `frozen_gen5_tacnet_v2` | 81.3% | 81.2% | 71.6% | 41.0% / 89.7% |

### Per-Session LOSO Detail (4F: Held-Out Classical vs Frozen Gen 5)

| Held-Out Session | N Test | Classes | HGBDT 6-Cls / Known-SKU Fresh | RF 6-Cls / Known-SKU Fresh | Frozen Gen 5 6-Cls / Known-SKU Fresh |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `20261228_glove_win_01` | 71 | 4/6 | 7.0% / 50.7% | 11.3% / 50.7% | 100.0% / 100.0% |
| `20261228_glove_win_02` | 57 | 2/6 | 49.1% / 80.7% | 45.6% / 80.7% | 100.0% / 100.0% |
| `20261228_glove_win_03` | 5 | 1/6 | 40.0% / 80.0% | 60.0% / 100.0% | 100.0% / 100.0% |
| `20261229_glove_win_02` | 778 | 6/6 | 11.6% / 43.7% | 14.1% / 42.0% | 100.0% / 100.0% |
| `20261230_glove_win_02` | 1111 | 6/6 | 14.2% / 44.4% | 14.8% / 45.0% | 91.9% / 97.0% |
| `20261231_glove_win_02` | 83 | 1/6 | 59.0% / 79.5% | 63.9% / 83.1% | 48.2% / 75.9% |

## 7. Largest Cross-Device Physical Feature Distribution Shifts (4F)

| Rank | Feature | Family | Max Cross-Device z-Gap | Per-Device Mean z-Score |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `spatial_crackle_map_mean` | `crust_crackle` | 1.73σ | `glove_win_01`=+0.02, `glove_win_02`=-0.01, `glove_win_03`=+1.72 |
| 2 | `spatial_crackle_map_max` | `crust_crackle` | 1.31σ | `glove_win_01`=-0.07, `glove_win_02`=-0.00, `glove_win_03`=+1.23 |
| 3 | `finger_compliance_cv` | `multifinger_temporal_dynamics` | 1.25σ | `glove_win_01`=+0.51, `glove_win_02`=-0.02, `glove_win_03`=-0.74 |
| 4 | `crackle_drops_mean` | `crust_crackle` | 0.89σ | `glove_win_01`=+0.86, `glove_win_02`=-0.03, `glove_win_03`=-0.01 |
| 5 | `crackle_drops_max` | `crust_crackle` | 0.86σ | `glove_win_01`=+0.74, `glove_win_02`=-0.03, `glove_win_03`=-0.12 |
| 6 | `spatial_shear_map_mean` | `tangential_shear_friction` | 0.74σ | `glove_win_01`=-0.08, `glove_win_02`=+0.00, `glove_win_03`=+0.65 |
| 7 | `duration_s` | `multifinger_temporal_dynamics` | 0.72σ | `glove_win_01`=+0.29, `glove_win_02`=-0.01, `glove_win_03`=-0.42 |
| 8 | `active_finger_count` | `multifinger_temporal_dynamics` | 0.71σ | `glove_win_01`=-0.22, `glove_win_02`=+0.01, `glove_win_03`=-0.70 |
| 9 | `early_compliance_mm2_per_n` | `stiffness_compliance` | 0.68σ | `glove_win_01`=-0.10, `glove_win_02`=+0.01, `glove_win_03`=-0.68 |
| 10 | `spatial_cross_finger_disagree` | `multifinger_temporal_dynamics` | 0.68σ | `glove_win_01`=+0.66, `glove_win_02`=-0.02, `glove_win_03`=+0.29 |
