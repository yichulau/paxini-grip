# WS-D3 Classical Mechanical Baselines & 4F→2F Transfer Ablation (PROVISIONAL)

- **Generated UTC:** `2026-12-31T08:38:23+00:00`
- **Dataset SHA-256:** `926103f722b5b7ff99b33a25d997d961df558a07ee8f9026c49b1e84eafd38b1` (2239 episodes, 2166 specimens)
- **Split Manifest:** `provisional_specimen_seed42_5add710ff1` (**PROVISIONAL**)

> **PROVISIONAL NOTICE:** All classical baseline and transfer ablation metrics below are **PROVISIONAL** (computed on `physical_specimen_id`-grouped splits with zero specimen leakage) until WS-B's corrected grouped splits and frozen final holdout are merged.

## 1. Main Model & 4F→2F Transfer Ablation Matrix (Held-Out Test Split)

| Entry | Regime | Feats | 4F 6-Cls Acc / F1 | Sim-2F(Strong) Acc / F1 | Sim-2F(Idx+Mid) Acc / F1 | Δ(4F→Idx+Mid) | 4F Known-SKU Fresh | Sim-2F(Idx+Mid) Known-SKU Fresh | 4F ECE / NLL | 4F OOD AUROC | p50 ms |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `hgbdt_4f_phys40` | `train_4f_only` | `phys_40` | 51.5% / 49.9% | 43.6% / 41.0% | 40.7% / 39.5% | -10.8 pp | 77.1% | 67.6% | 0.185 / 1.399 | 0.970 | 138.78 |
| `rf_4f_phys40` | `train_4f_only` | `phys_40` | 55.4% / 54.4% | 45.0% / 40.9% | 39.4% / 36.5% | -16.0 pp | 77.6% | 67.3% | 0.157 / 1.272 | 0.970 | 5.03 |
| `extratrees_4f_phys40` | `train_4f_only` | `phys_40` | 54.9% / 54.0% | 40.0% / 34.8% | 34.9% / 30.6% | -20.0 pp | 77.8% | 66.2% | 0.172 / 1.297 | 0.970 | 5.00 |
| `logreg_4f_phys40` | `train_4f_only` | `phys_40` | 49.4% / 47.9% | 39.4% / 34.8% | 34.7% / 31.3% | -14.7 pp | 76.1% | 67.6% | 0.068 / 1.324 | 0.970 | 0.13 |
| `hgbdt_4f_phys28` | `train_4f_only` | `phys_28` | 51.5% / 50.1% | 41.4% / 38.8% | 36.9% / 36.1% | -14.6 pp | 78.8% | 62.9% | 0.193 / 1.417 | 0.972 | 162.61 |
| `hgbdt_4f_phys40_seq` | `train_4f_only` | `phys_40_plus_seq` | 58.2% / 57.3% | 46.8% / 43.9% | 40.3% / 39.0% | -18.0 pp | 79.2% | 67.3% | 0.139 / 1.285 | 0.995 | 104.11 |
| `hgbdt_multiview_phys40` | `train_multiview_4f_2f` | `phys_40` | 55.4% / 53.6% | 55.3% / 53.7% | 52.8% / 52.4% | -2.6 pp | 79.5% | 76.1% | 0.108 / 1.266 | 0.962 | 261.49 |
| `hgbdt_multiview_phys40_seq` | `train_multiview_4f_2f` | `phys_40_plus_seq` | 57.0% / 55.8% | 55.3% / 54.4% | 51.4% / 50.1% | -5.6 pp | 82.1% | 75.4% | 0.116 / 1.229 | 0.992 | 108.41 |
| `rf_multiview_phys40` | `train_multiview_4f_2f` | `phys_40` | 53.9% / 53.1% | 51.2% / 48.9% | 50.1% / 49.7% | -3.8 pp | 79.2% | 75.6% | 0.148 / 1.289 | 0.962 | 4.99 |
| `logreg_multiview_phys40` | `train_multiview_4f_2f` | `phys_40` | 48.0% / 45.7% | 47.6% / 44.9% | 42.7% / 43.1% | -5.2 pp | 74.5% | 70.2% | 0.046 / 1.328 | 0.962 | 0.12 |
| `hgbdt_sim2f_idxmid_only_phys40` | `train_sim2f_index_middle_only` | `phys_40` | 38.0% / 34.3% | 38.0% / 35.1% | 53.0% / 52.3% | +15.1 pp | 63.7% | 78.8% | 0.281 / 2.005 | 0.819 | 68.90 |
| `rf_sim2f_idxmid_only_phys40` | `train_sim2f_index_middle_only` | `phys_40` | 36.5% / 32.7% | 39.1% / 33.4% | 54.1% / 53.8% | +17.6 pp | 65.4% | 79.2% | 0.052 / 1.572 | 0.819 | 4.79 |

## 2. 5-Fold Specimen-Grouped Cross-Validation Stability (PROVISIONAL)

| Model | Feature Set | 4F 6-Cls Acc (Mean ± Std) | 4F Macro-F1 (Mean ± Std) | Sim-2F(Idx+Mid) 6-Cls Acc (Mean ± Std) | Sim-2F(Idx+Mid) Macro-F1 (Mean ± Std) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `classical_hist_gbdt` | `phys_40` | 57.6% ± 2.7% | 56.4% ± 2.7% | 57.0% ± 1.5% | 56.6% ± 1.6% |
| `classical_hist_gbdt` | `phys_40_plus_seq` | 60.5% ± 2.7% | 59.0% ± 2.6% | 61.0% ± 2.1% | 60.5% ± 2.4% |
| `classical_random_forest` | `phys_40` | 55.5% ± 1.7% | 54.5% ± 2.2% | 57.0% ± 1.8% | 56.6% ± 2.1% |
| `classical_logreg_l2` | `phys_40` | 48.5% ± 2.0% | 47.1% ± 2.0% | 50.6% ± 2.0% | 50.2% ± 2.0% |
