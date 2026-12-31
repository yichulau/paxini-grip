# WS-D Quantitative Root-Cause Audit (f5e872b4)

- **Runtime:** `runtimes/ws-b4-gen5-repro-l4` (NVIDIA L4, peak PyTorch VRAM `0.109 GB`)
- **Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386` | **P6 Split SHA-256:** `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`
- **Safety Guards:** `untouched_final_holdout` (`440` eps) LOCKED OUT; hard-surface session untouched; **NO model promoted**.
- **Run Window:** `2026-12-31T11:22:35.489659+00:00` -> `2026-12-31T11:33:22.587962+00:00` (`647.1s`)

## 1. Collection Batch Shortcuts (Active-Contact Batch-ID Probe Within a Single Class)

5-fold CV predicting `batch_id` (R1 vs R2) strictly within a single bread/freshness class from **active-contact features only**:

| Class | R1/R2 (n) | CV | Modality | RAW LogReg Acc (AUC) | RAW HGBDT Acc (AUC) | DEF LogReg Acc (AUC) | DEF HGBDT Acc (AUC) |
|---|---|---|---|---|---|---|---|
| `croissant|verified_fresh` | 200/95 | StratifiedGroupKFold | `physics_40` | 0.9017 (0.9569) | 0.9288 (0.9794) | 0.8915 (0.9511) | 0.8983 (0.9672) |
| `croissant|verified_fresh` | 200/95 | StratifiedGroupKFold | `seq_6ch_summary` | 0.8441 (0.9147) | 0.8983 (0.9486) | 0.8542 (0.9192) | 0.9085 (0.9484) |
| `croissant|verified_fresh` | 200/95 | StratifiedGroupKFold | `spatial_10ch_summary` | 0.8881 (0.9534) | 0.8746 (0.9471) | 0.9356 (0.9723) | 0.9322 (0.9803) |
| `croissant|verified_fresh` | 200/95 | StratifiedGroupKFold | `combined_126` | 0.9356 (0.9821) | 0.9254 (0.9837) | 0.9390 (0.9858) | 0.9458 (0.9866) |
| `croissant|verified_stale` | 200/95 | StratifiedGroupKFold | `physics_40` | 0.9119 (0.9563) | 0.8780 (0.9467) | 0.8814 (0.9443) | 0.8949 (0.9453) |
| `croissant|verified_stale` | 200/95 | StratifiedGroupKFold | `seq_6ch_summary` | 0.7729 (0.8512) | 0.7729 (0.8216) | 0.7797 (0.8506) | 0.8034 (0.8556) |
| `croissant|verified_stale` | 200/95 | StratifiedGroupKFold | `spatial_10ch_summary` | 0.8305 (0.9087) | 0.8576 (0.9105) | 0.8102 (0.9117) | 0.8203 (0.9030) |
| `croissant|verified_stale` | 200/95 | StratifiedGroupKFold | `combined_126` | 0.8881 (0.9593) | 0.8949 (0.9462) | 0.8983 (0.9551) | 0.8983 (0.9621) |
| `soft_bun|verified_fresh` | 200/117 | StratifiedGroupKFold | `physics_40` | 0.9117 (0.9589) | 0.8991 (0.9534) | 0.9022 (0.9494) | 0.8738 (0.9403) |
| `soft_bun|verified_fresh` | 200/117 | StratifiedGroupKFold | `seq_6ch_summary` | 0.8833 (0.9265) | 0.8959 (0.9130) | 0.8139 (0.8839) | 0.8265 (0.8815) |
| `soft_bun|verified_fresh` | 200/117 | StratifiedGroupKFold | `spatial_10ch_summary` | 0.8959 (0.9359) | 0.8675 (0.9376) | 0.8612 (0.9320) | 0.8612 (0.9162) |
| `soft_bun|verified_fresh` | 200/117 | StratifiedGroupKFold | `combined_126` | 0.9274 (0.9764) | 0.9148 (0.9693) | 0.9022 (0.9560) | 0.9022 (0.9577) |
| `white_sandwich_bread|verified_stale` | 74/96 | StratifiedGroupKFold | `physics_40` | 0.8706 (0.9502) | 0.9059 (0.9651) | 0.8824 (0.9614) | 0.9118 (0.9642) |
| `white_sandwich_bread|verified_stale` | 74/96 | StratifiedGroupKFold | `seq_6ch_summary` | 0.8294 (0.9051) | 0.8588 (0.9347) | 0.7412 (0.7931) | 0.8294 (0.9112) |
| `white_sandwich_bread|verified_stale` | 74/96 | StratifiedGroupKFold | `spatial_10ch_summary` | 0.8118 (0.8870) | 0.8000 (0.8836) | 0.8059 (0.8785) | 0.7941 (0.8657) |
| `white_sandwich_bread|verified_stale` | 74/96 | StratifiedGroupKFold | `combined_126` | 0.8647 (0.9383) | 0.9235 (0.9800) | 0.8765 (0.9323) | 0.9294 (0.9797) |

### Top-10 Most Batch-Separating Active-Contact Features (Mean Across 4 Multi-Batch Classes)

#### RAW Active-Contact Features
| Rank | Feature | Mean ROC-AUC | Mean |Cohen's d| | Max ROC-AUC |
|---:|---|---:|---:|---:|
| 1 | `phys:peak_kpa_per_n` | 0.7795 | 1.1514 | 0.9082 |
| 2 | `phys:shear_ratio_mu_max` | 0.7617 | 1.1812 | 0.9087 |
| 3 | `seq:shear_ratio:max` | 0.7577 | 1.0868 | 0.9077 |
| 4 | `seq:shear_ratio:mean` | 0.7565 | 1.0506 | 0.8669 |
| 5 | `seq:shear_ratio:q75` | 0.7558 | 1.0242 | 0.8699 |
| 6 | `phys:shear_ratio_mu_mean` | 0.7495 | 1.0034 | 0.8596 |
| 7 | `phys:peak_compliance_mm2_per_n` | 0.7254 | 0.7916 | 0.7887 |
| 8 | `seq:kpa_norm:std` | 0.7232 | 0.8408 | 0.7991 |
| 9 | `seq:shear_ratio:q25` | 0.7191 | 0.8963 | 0.8388 |
| 10 | `phys:duration_s` | 0.7073 | 0.5928 | 0.7528 |

#### DEFENDED Active-Contact Features (After `apply_shortcut_defences`)
| Rank | Feature | Mean ROC-AUC | Mean |Cohen's d| | Max ROC-AUC |
|---:|---|---:|---:|---:|
| 1 | `phys:peak_kpa_per_n` | 0.7606 | 1.0451 | 0.8719 |
| 2 | `phys:spatial_roughness_mean` | 0.7518 | 0.9361 | 0.7743 |
| 3 | `sp:peak_fy_norm:mean` | 0.7514 | 0.9254 | 0.9141 |
| 4 | `phys:duration_s` | 0.7323 | 0.6334 | 0.7988 |
| 5 | `phys:peak_compliance_mm2_per_n` | 0.7271 | 0.8104 | 0.8060 |
| 6 | `sp:peak_shear_ratio:std` | 0.7202 | 0.7015 | 0.8627 |
| 7 | `phys:taxel_cv_mean` | 0.7141 | 0.8121 | 0.8214 |
| 8 | `phys:shear_ratio_mu_mean` | 0.7131 | 0.7887 | 0.8034 |
| 9 | `seq:shear_ratio:q75` | 0.7115 | 0.7565 | 0.8106 |
| 10 | `seq:shear_ratio:mean` | 0.7095 | 0.7808 | 0.8023 |

## 2. Sensor Calibration Drift Across Batches & Diagnostic Ablations

### 2.1 Pooled R1 vs R2 Distribution Shift (4 Multi-Batch Classes)
| Feature | R1 Mean +/- Std | R2 Mean +/- Std | Delta | KS Stat | Cohen's d |
|---|---|---|---|---:|---:|
| `peak_fz_raw_n` | 8.0408 +/- 3.3435 | 6.3387 +/- 2.9957 | -1.7021 | 0.2502 | -0.5290 |
| `peak_fz_def_n` | 7.0879 +/- 2.8986 | 5.5375 +/- 2.2191 | -1.5504 | 0.2448 | -0.5818 |
| `peak_contact_area_def_mm2` | 194.8576 +/- 29.8583 | 194.1807 +/- 34.2197 | -0.6769 | 0.0560 | -0.0214 |
| `early_compliance_mm2_per_n` | 50.0942 +/- 13.9021 | 50.0624 +/- 14.9411 | -0.0317 | 0.0709 | -0.0022 |
| `peak_compliance_mm2_per_n` | 24.5129 +/- 14.4731 | 34.7126 +/- 16.6255 | +10.1997 | 0.3760 | +0.6661 |
| `hysteresis_pct` | 44.5358 +/- 27.5724 | 41.8595 +/- 27.2333 | -2.6763 | 0.0563 | -0.0975 |
| `springback_pct` | 55.4642 +/- 27.5724 | 58.1405 +/- 27.2333 | +2.6763 | 0.0563 | +0.0975 |
| `shear_ratio_mu_mean` | 1.6645 +/- 0.6728 | 2.0181 +/- 0.7133 | +0.3535 | 0.2132 | +0.5137 |
| `relax_pct` | 15.3643 +/- 9.9625 | 15.4269 +/- 9.9097 | +0.0626 | 0.0547 | +0.0063 |
| `taxel_cv_mean` | 0.3022 +/- 0.0601 | 0.2726 +/- 0.065 | -0.0297 | 0.2620 | -0.4786 |
| `duration_s` | 2.2539 +/- 0.4833 | 2.1902 +/- 0.6529 | -0.0637 | 0.2814 | -0.1153 |
| `crackle_drops_mean` | 1.4301 +/- 1.3616 | 1.3981 +/- 1.5638 | -0.0321 | 0.0794 | -0.0223 |
| `peak_kpa_per_n` | 311.4037 +/- 81.4108 | 267.4703 +/- 76.3502 | -43.9335 | 0.2244 | -0.5522 |
| `resting_fz_offset_n` | 0.9654 +/- 1.0089 | 0.8014 +/- 1.1225 | -0.1640 | 0.2188 | -0.1558 |
| `resting_taxel_l2` | 13.4019 +/- 6.097 | 10.9815 +/- 6.6959 | -2.4204 | 0.2217 | -0.3825 |

### 2.2 Ablation 2a: `A_prime` WITHOUT vs WITH `apply_shortcut_defences` (`train 890 -> indep_val 475`)
| Variant | 6-Class 4F Acc | 6-Class Sim-2F (I+M) Acc | Strict 4-Class 4F Acc | 3-SKU Acc (4F) | Blind Freshness Acc (4F) |
|---|---:|---:|---:|---:|---:|
| A_prime (RAW, no defences) | 0.2484 | 0.1895 | 0.2630 | 0.3432 | 0.5347 |
| A_prime (DEFENDED) | 0.1600 | 0.1600 | 0.1985 | 0.2421 | 0.4084 |

Exact shortcut-defence delta (DEFENDED - RAW): **4F = `-8.84 pp`**, **Sim-2F (I+M) = `-2.95 pp`**, **Strict 4-Class = `-6.45 pp`**.

### 2.3 Ablation 2b: Modality Ablation (`train 890 -> indep_val 475`, Defended)
| Modality | LogReg 4F | HGBDT 4F | TacNetV2 4F | TacNetV2 Sim-2F (I+M) | TacNetV2 3-SKU (4F) | TacNetV2 Freshness (4F) |
|---|---:|---:|---:|---:|---:|---:|
| `physics_only` | 0.1474 | 0.1747 | 0.1768 | 0.1979 | 0.3011 | 0.4821 |
| `seq_only` | 0.1874 | 0.1768 | 0.1663 | 0.1811 | 0.2905 | 0.5284 |
| `spatial_only` | 0.1284 | 0.1663 | 0.2000 | 0.2126 | 0.2947 | 0.4884 |
| `full` | 0.1600 | 0.1726 | 0.1600 | 0.1600 | 0.2421 | 0.4084 |

### 2.4 Ablation 2c: Normalization / Calibration Alignment Diagnostic (`train 890 -> indep_val 475`)
| Normalization Variant | LogReg 6-Cls 4F | HGBDT 6-Cls 4F | LogReg Strict-4 4F | HGBDT Strict-4 4F | TacNetV2 6-Cls 4F | TacNetV2 Sim-2F (I+M) | TacNetV2 Strict-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_train_znorm` | 0.1474 | 0.1747 | 0.1861 | 0.1836 | 0.1600 | 0.1600 | 0.1985 |
| `unsupervised_split_znorm` | 0.1474 | 0.2084 | 0.2084 | 0.2208 | 0.1958 | 0.2063 | 0.2357 |
| `per_calibration_znorm` | 0.1158 | 0.2189 | 0.2506 | 0.1216 | 0.1663 | 0.1137 | 0.0769 |
| `per_batch_znorm` | 0.0884 | 0.1537 | 0.2357 | 0.0124 | — | — | — |
| `oracle_global_r2_drift_removal` | 0.1789 | 0.2063 | 0.2258 | 0.2457 | 0.1537 | 0.1789 | 0.1960 |
| `oracle_loco_r2_drift_removal` | 0.1411 | 0.1811 | 0.1414 | 0.1514 | — | — | — |

## 3. Sensor Mapping, Glove & Per-Finger Audit

- **2,239 GOLD Episodes (metadata only; 0 holdout tensors accessed):**
  - `glove_win_01 | Index-Tip/Middle-Tip/Ring-Tip/Little-Tip`: **3**
  - `glove_win_01 | Thumb-Tip/Index-Tip/Middle-Tip/Ring-Tip`: **68**
  - `glove_win_02 | Index-Tip/Middle-Tip/Little-Tip`: **134**
  - `glove_win_02 | Index-Tip/Middle-Tip/Ring-Tip/Little-Tip`: **2024**
  - `glove_win_02 | Thumb-Tip/Index-Tip/Middle-Tip/Ring-Tip`: **5**
  - `glove_win_03 | Thumb-Tip/Index-Tip/Middle-Tip/Ring-Tip`: **5**
- **Unpacked 253 Shift Manifests:** `8` manifests missing `Index-Tip` (all `glove_win_01`, Dec 28); `61` manifests missing `Ring-Tip` (`{'glove_win_02': 61}`).
- **Real 2F episodes:** `n = 0 (UNKNOWN)`. All 2F numbers below are strictly **Simulated 2F (`Index-Tip + Middle-Tip` by name)**.

### Per-Glove & Per-Finger Accuracy on `independent_val` (475)
| Model | 4F Overall | Sim-2F (I+M) | glove_win_01 (4F / I+M) | glove_win_02 (4F / I+M) | Index-Only | Middle-Only | Ring-Only | Little-Only |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `Frozen_Gen5_RAW` | 0.8105 | 0.6926 | — | 0.8105 / 0.6926 (n=475) | — | — | — | — |
| `Frozen_Gen5_DEFENDED` | 0.6779 | 0.5747 | — | 0.6779 / 0.5747 (n=475) | 0.3074 | 0.5411 | 0.2611 | 0.2800 |
| `A_prime` | 0.1600 | 0.1600 | — | 0.1600 / 0.1600 (n=475) | 0.1326 | 0.1747 | 0.1053 | 0.1768 |
| `B_prime_scratch` | 0.1853 | 0.1747 | — | 0.1853 / 0.1747 (n=475) | 0.0800 | 0.1768 | 0.0926 | 0.1558 |
| `C_prime_scratch` | 0.1326 | 0.1768 | — | 0.1326 / 0.1768 (n=475) | 0.1116 | 0.2168 | 0.0737 | 0.1937 |
| `B_prime_finetune` | 0.6400 | 0.5347 | — | 0.6400 / 0.5347 (n=475) | 0.2821 | 0.4589 | 0.2358 | 0.2526 |
| `C_prime_finetune` | 0.6063 | 0.4842 | — | 0.6063 / 0.4842 (n=475) | 0.2926 | 0.4379 | 0.1874 | 0.2674 |
| `E_prime_finetune` | 0.6000 | 0.4884 | — | 0.6000 / 0.4884 (n=475) | 0.2842 | 0.4484 | 0.1874 | 0.2526 |

## 4. Label Quality & Confusion Decomposition (`independent_val`, n=475)

| Model | 4F Joint Acc | 4F Macro-F1 | 4F 3-SKU Acc | 4F Blind Fresh | 4F Known-SKU Fresh | Sim-2F (I+M) Joint | Sim-2F 3-SKU | Sim-2F Blind Fresh | Sim-2F Known-SKU Fresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_Gen5_RAW` | 0.8105 | 0.8026 | 0.8211 | 0.9074 | 0.9305 | 0.6926 | 0.7158 | 0.8379 | 0.8905 |
| `Frozen_Gen5_DEFENDED` | 0.6779 | 0.6921 | 0.7116 | 0.8126 | 0.9053 | 0.5747 | 0.6484 | 0.7326 | 0.8105 |
| `A_prime` | 0.1600 | 0.1498 | 0.2421 | 0.4084 | 0.5537 | 0.1600 | 0.2253 | 0.4421 | 0.5958 |
| `B_prime_scratch` | 0.1853 | 0.1770 | 0.2400 | 0.4779 | 0.6084 | 0.1747 | 0.2568 | 0.4168 | 0.6316 |
| `C_prime_scratch` | 0.1326 | 0.1279 | 0.2337 | 0.4105 | 0.5684 | 0.1768 | 0.2421 | 0.4274 | 0.5200 |
| `B_prime_finetune` | 0.6400 | 0.6443 | 0.6653 | 0.7832 | 0.8737 | 0.5347 | 0.5895 | 0.7242 | 0.8189 |
| `C_prime_finetune` | 0.6063 | 0.6057 | 0.6358 | 0.7726 | 0.8505 | 0.4842 | 0.5537 | 0.6674 | 0.7411 |
| `E_prime_finetune` | 0.6000 | 0.5994 | 0.6316 | 0.7453 | 0.8442 | 0.4884 | 0.5495 | 0.6611 | 0.7389 |

### Freshness-Indicator Inversion Check (Croissant R1 vs R2)
| Feature | R1 Fresh - Stale | R2 Fresh - Stale | Sign Inverted? | R2 Fresh Closer to R1 Stale? | R2 Stale Closer to R1 Fresh? |
|---|---:|---:|:---:|:---:|:---:|
| `early_compliance_mm2_per_n` | +2.3228 | +0.5876 | no | YES | no |
| `peak_compliance_mm2_per_n` | -2.9810 | -1.7892 | no | YES | no |
| `hysteresis_pct` | -8.4422 | -8.0254 | no | no | YES |
| `springback_pct` | +8.4422 | +8.0254 | no | no | YES |
| `peak_fz_def_n` | +1.6458 | +0.5711 | no | YES | no |
| `peak_contact_area_def_mm2` | +5.1538 | +10.5652 | no | no | no |
| `relax_pct` | +7.4366 | -0.9961 | YES | YES | YES |
| `shear_ratio_mu_mean` | -0.2463 | -0.3522 | no | YES | no |
| `crackle_drops_mean` | -0.2708 | +0.0579 | YES | no | YES |
| `taxel_cv_mean` | +0.0166 | +0.0016 | no | YES | no |
| `peak_kpa_per_n` | +22.1544 | -41.5867 | YES | YES | no |

## 5. Gen 5 Pretraining Overlap (358) vs Strictly Unseen Post-Cutoff (117 `SOFT-FRESH-R2`)

| Model | Pre-Cutoff 358 (4F / I+M) | Unseen 117 (4F / I+M) | Unseen 117 Predicted Class Distribution (4F) |
|---|---|---|---|
| `Frozen_Gen5_RAW` | 1.0000 / 0.8324 | 0.2308 / 0.2650 | croissant|verified_fresh: 31 (26.5%), soft_bun|verified_fresh: 27 (23.1%), white_sandwich_bread|verified_stale: 25 (21.4%), white_sandwich_bread|verified_fresh: 18 (15.4%), croissant|verified_stale: 13 (11.1%), soft_bun|verified_stale: 3 (2.6%) |
| `Frozen_Gen5_DEFENDED` | 0.8017 / 0.6676 | 0.2991 / 0.2906 | soft_bun|verified_fresh: 35 (29.9%), white_sandwich_bread|verified_stale: 29 (24.8%), croissant|verified_fresh: 27 (23.1%), croissant|verified_stale: 13 (11.1%), white_sandwich_bread|verified_fresh: 11 (9.4%), soft_bun|verified_stale: 2 (1.7%) |
| `A_prime` | 0.1453 / 0.1006 | 0.2051 / 0.3419 | white_sandwich_bread|verified_stale: 43 (36.8%), soft_bun|verified_fresh: 24 (20.5%), croissant|verified_fresh: 19 (16.2%), croissant|verified_stale: 14 (12.0%), white_sandwich_bread|verified_fresh: 12 (10.3%), soft_bun|verified_stale: 5 (4.3%) |
| `B_prime_scratch` | 0.1816 / 0.1201 | 0.1966 / 0.3419 | white_sandwich_bread|verified_stale: 49 (41.9%), soft_bun|verified_fresh: 23 (19.7%), white_sandwich_bread|verified_fresh: 17 (14.5%), croissant|verified_stale: 13 (11.1%), croissant|verified_fresh: 12 (10.3%), soft_bun|verified_stale: 3 (2.6%) |
| `C_prime_scratch` | 0.1089 / 0.2011 | 0.2051 / 0.1026 | croissant|verified_fresh: 36 (30.8%), white_sandwich_bread|verified_stale: 31 (26.5%), soft_bun|verified_fresh: 24 (20.5%), croissant|verified_stale: 18 (15.4%), white_sandwich_bread|verified_fresh: 5 (4.3%), soft_bun|verified_stale: 3 (2.6%) |
| `B_prime_finetune` | 0.7570 / 0.6229 | 0.2821 / 0.2650 | white_sandwich_bread|verified_stale: 35 (29.9%), soft_bun|verified_fresh: 33 (28.2%), croissant|verified_fresh: 20 (17.1%), white_sandwich_bread|verified_fresh: 14 (12.0%), croissant|verified_stale: 11 (9.4%), soft_bun|verified_stale: 4 (3.4%) |
| `C_prime_finetune` | 0.7765 / 0.5922 | 0.0855 / 0.1538 | white_sandwich_bread|verified_stale: 34 (29.1%), croissant|verified_fresh: 32 (27.4%), croissant|verified_stale: 28 (23.9%), white_sandwich_bread|verified_fresh: 11 (9.4%), soft_bun|verified_fresh: 10 (8.5%), soft_bun|verified_stale: 2 (1.7%) |
| `E_prime_finetune` | 0.7682 / 0.5922 | 0.0855 / 0.1709 | white_sandwich_bread|verified_stale: 38 (32.5%), croissant|verified_stale: 28 (23.9%), croissant|verified_fresh: 27 (23.1%), white_sandwich_bread|verified_fresh: 11 (9.4%), soft_bun|verified_fresh: 10 (8.5%), soft_bun|verified_stale: 3 (2.6%) |

### Feature-Space Diagnosis of `SOFT-FRESH-R2` (117 Unseen Episodes)
- Nearest wrong `train` (R1) class centroid (defended): **`white_sandwich_bread|verified_stale`**
- L2 distances to `train` (R1) centroids (defended): `{'croissant|verified_fresh': 5.3774, 'croissant|verified_stale': 5.0298, 'soft_bun|verified_fresh': 4.0352, 'soft_bun|verified_stale': 5.1283, 'white_sandwich_bread|verified_fresh': 4.1419, 'white_sandwich_bread|verified_stale': 3.3593}`
- L2 distances to `train` (R1) centroids (Gen 5 RAW): `{'croissant|verified_fresh': 5.199, 'croissant|verified_stale': 4.7766, 'soft_bun|verified_fresh': 3.7773, 'soft_bun|verified_stale': 4.9695, 'white_sandwich_bread|verified_fresh': 3.8117, 'white_sandwich_bread|verified_stale': 3.1489}`

| Feature | SOFT-FRESH-R1 z | SOFT-FRESH-R2 (Unseen) z | Nearest Wrong Class z | Delta (R2-R1) z | Closer to Wrong by z |
|---|---:|---:|---:|---:|---:|
| `fz_slope_norm` | -0.226 | +0.727 | +0.664 | +0.953 | +0.891 |
| `shear_ratio_mu_max` | -0.477 | +0.752 | +0.347 | +1.229 | +0.824 |
| `spatial_roughness_mean` | +0.110 | -0.806 | -0.713 | -0.916 | +0.822 |
| `duration_s` | -0.156 | +0.775 | +0.652 | +0.930 | +0.807 |
| `active_finger_count` | +0.136 | -0.427 | -0.389 | -0.563 | +0.525 |
| `crackle_map_max` | -0.125 | +0.659 | +0.370 | +0.784 | +0.495 |
| `taxel_cv_mean` | -0.106 | -0.585 | -0.538 | -0.480 | +0.433 |
| `yuan_comp_ratio_40` | +0.140 | -0.299 | -0.287 | -0.439 | +0.427 |
| `shear_ratio_mu_mean` | +0.020 | +1.196 | +0.422 | +1.175 | +0.402 |
| `peak_kpa_per_n` | -0.568 | +0.006 | +0.212 | +0.574 | +0.367 |

