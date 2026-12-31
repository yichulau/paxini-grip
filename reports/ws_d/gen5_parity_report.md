# WS-D1 Frozen Gen 5 Checkpoint & Numerical Parity Report (PASS)

- **Generated UTC:** `2026-12-31T08:33:58+00:00`
- **Checkpoint:** `models/bakery_tacnet_v2.npz` (SHA-256: `01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7`)
- **Architecture / Generation:** `tacnet_v2_spatial` (Gen `5`, `218,810` params, `888,676` bytes)
- **Overall Parity Status:** **PASS**

## 1. Checkpoint Structural & Numerical Integrity

- Required weight keys present: `52` / `52` (missing: `0`)
- Non-finite weights: `0` | All feature stds > 0: `True`
- Calibration temperature: `1.199547` | Mahalanobis OOD threshold: `21.333536`
- `ood_inv_cov` SPD check: `True` (min eig=`3.640384`, max eig=`64.741907`, sym err=`0.00e+00`)

## 2. Independent Float64 Reference Parity (Real Physical 4F + Sim-2F Episodes)

| Check | Measured | Tolerance / Target | Status |
| :--- | :---: | :---: | :---: |
| Samples checked (`4f` + `sim_2f_index_middle`) | `71` (`{'4f': 35, 'sim_2f_index_middle': 36}`) | >= 1 | PASS |
| Max abs logit diff (float32 vs float64 ref) | `3.336e-06` | `< 1.0e-4` | PASS |
| Max abs probability diff | `5.560e-07` | `< 1.0e-4` | PASS |
| Max abs 32-dim embedding diff | `2.151e-06` | `< 1.0e-4` | PASS |
| Max abs Mahalanobis OOD distance diff | `8.764e-06` | `< 1.0e-3` | PASS |
| Argmax class agreement | `100.00%` | `100.00%` | PASS |
| OOD flag agreement | `100.00%` | `100.00%` | PASS |
| Repeat-call determinism diff | `0.000e+00` | `0.0` | PASS |

## 3. BatchNorm-Folding Algebraic Parity (`fold_conv1d_bn`, `fold_linear_bn`)

- `Conv1d + BatchNorm1d` (dilated, k=3, d=2) max abs diff: `3.051e-07` (tol `< 1.0e-5`, passed=`True`)
- `Linear + BatchNorm1d` max abs diff: `1.471e-07` (tol `< 1.0e-5`, passed=`True`)

## 4. Live PyTorch Runtime Kernel Check

- **PyTorch installed in this venv:** `False` — PyTorch is not installed in this Mac Studio CPU inference environment (heavy GPU PyTorch training runs on Google Colab). Numerical parity is verified via the independent float64 reference implementation + exact BatchNorm-folding equivalence proof; run this same function on Colab to verify live PyTorch kernel agreement.
