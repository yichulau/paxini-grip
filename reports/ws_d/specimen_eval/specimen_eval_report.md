# WS-D Sections 10 & 11: Specimen- & Batch-Grouped Evaluation Report

- **Generated UTC:** `2026-12-31T13:58:55.635667+00:00`
- **WS-B P6 Split SHA-256:** `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282`
- **Holdout Protection:** `440` `untouched_final_holdout` SHAs LOCKED OUT (`holdout_leakage_verified_zero=True`)
- **Bootstrap Unit:** `cluster` (`n_resamples=1000`, `seed=42`)
- **Eval Cluster Grouping:** `475` episodes -> `23` clusters (`{'batch_calibration': 475}`)
- **Native 2F Status:** `UNMEASURED (n=0)` (strictly separate from Simulated 2F `Index-Tip + Middle-Tip` by name)
- **P1-3 Real Non-Bread Status:** `BLOCKED` (`n_valid_episodes=0`, `n_clusters=0`; synthetic probes non-qualifying)
- **Promote Candidate:** `False`

> **Grouping Audit Warning:** HISTORICAL PER-PINCH SPECIMEN IDs FLAGGED AS NON-INDEPENDENT: 475/475 episodes use auto-incrementing per-pinch physical_specimen_id values and are grouped by (batch_id, calibration_id) (23 clusters) rather than treating each pinch as an independent specimen.

## Cluster Structure & CI Validity Caveats (P1-4)

- 475 validation episodes form 23 (batch_id, calibration_id) clusters across 6 unique batches.
- 14 of the 23 clusters (14/23) are recalibrations inside SOFT-FRESH-R2 (B20261229-LAPTOPV2-SOFT-FRESH-R2, 117 episodes).
- 3 of the 6 classes (3/6: croissant|verified_fresh, soft_bun|verified_stale, white_sandwich_bread|verified_fresh) have only one cluster, so their per-class recall CIs collapse to a point.
- The 95% cluster bootstrap CIs reflect variation within sessions (across calibration resets), NOT across independent batches.
- Historical clusters are (batch_id, calibration_id) groups, NOT verified physical specimens.

| Validation Batch | Short Label | Clusters (`batch_id, calibration_id`) | Share of Clusters | Episodes |
|---|---|---:|---:|---:|
| `B20261229-LAPTOPV2-SOFT-FRESH-R2` | `SOFT-FRESH-R2` | 14 | 14/23 (60.9%) | 117 |
| `B20261229-LAPTOPV2-WHITE-STALE-R2` | `WHITE-STALE-R2` | 4 | 4/23 (17.4%) | 96 |
| `B20261229-LAPTOPV2-CROIS-STALE-R2` | `CROIS-STALE-R2` | 2 | 2/23 (8.7%) | 95 |
| `B20261229-LAPTOPV2-CROIS-FRESH-R2` | `CROIS-FRESH-R2` | 1 | 1/23 (4.3%) | 95 |
| `B20261229-LAPTOPV2-SOFT-STALE-R1` | `SOFT-STALE-R1` | 1 | 1/23 (4.3%) | 36 |
| `B20261229-LAPTOPV2-WHITE-FRESH-R1` | `WHITE-FRESH-R1` | 1 | 1/23 (4.3%) | 36 |

| Class | Clusters | Batches | Episodes | Per-Class Recall CI Status |
|---|---:|---:|---:|---|
| `croissant|verified_fresh` | 1 | 1 | 95 | COLLAPSES TO POINT (1 cluster) |
| `croissant|verified_stale` | 2 | 1 | 95 | Within-session (2 clusters, 1 batch) |
| `soft_bun|verified_fresh` | 14 | 1 | 117 | Within-session (14 clusters, 1 batch) |
| `soft_bun|verified_stale` | 1 | 1 | 36 | COLLAPSES TO POINT (1 cluster) |
| `white_sandwich_bread|verified_fresh` | 1 | 1 | 36 | COLLAPSES TO POINT (1 cluster) |
| `white_sandwich_bread|verified_stale` | 4 | 1 | 96 | Within-session (4 clusters, 1 batch) |

## 1. Model Comparison (4F & Simulated-2F Index+Middle, 95% Cluster Bootstrap CIs)

| Model | Prep | Gen5 Overlap | 4F Ep 6-Cls Acc (95% CI) | 4F Batch-Boot 6-Cls (95% CI) | 4F Cluster Mean-Prob Acc (95% CI) | 4F 3-SKU Acc | 4F Blind / Known-SKU Fresh | Sim-2F (I+M) 6-Cls Acc | Strict 4-Cls (4F) | Unseen Post-117 (4F) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_Gen5` | defended | YES (358/475) | 0.672 [0.466, 0.806] | 0.672 [0.467, 0.878] | 0.522 [0.304, 0.696] | 0.707 [0.499, 0.839] | 0.8168 / 0.9053 | 0.585 [0.396, 0.715] | 0.665 [0.410, 0.804] | 0.291 [0.149, 0.437] |
| `Frozen_Gen5_raw` | raw | YES (358/475) | 0.810 [0.507, 0.952] | 0.810 [0.480, 1.000] | 0.478 [0.261, 0.696] | 0.821 [0.537, 0.957] | 0.9074 / 0.9305 | 0.693 [0.461, 0.835] | 0.794 [0.439, 0.942] | 0.231 [0.105, 0.409] |
| `B_prime_finetune` | defended | YES (358/475) | 0.644 [0.424, 0.798] | 0.644 [0.443, 0.893] | 0.522 [0.304, 0.739] | 0.676 [0.457, 0.827] | 0.7958 / 0.8716 | 0.530 [0.348, 0.668] | 0.667 [0.404, 0.816] | 0.274 [0.162, 0.443] |
| `C_prime_finetune` | defended | YES (358/475) | 0.613 [0.354, 0.771] | 0.613 [0.340, 0.880] | 0.435 [0.217, 0.652] | 0.642 [0.375, 0.801] | 0.7747 / 0.8505 | 0.505 [0.317, 0.679] | 0.606 [0.264, 0.782] | 0.094 [0.049, 0.143] |
| `E_prime_finetune` | defended | YES (358/475) | 0.600 [0.356, 0.764] | 0.600 [0.329, 0.887] | 0.391 [0.174, 0.609] | 0.629 [0.380, 0.794] | 0.7495 / 0.8421 | 0.499 [0.297, 0.670] | 0.603 [0.240, 0.773] | 0.094 [0.029, 0.135] |
| `Classical_LogReg_Flat6` | defended | NO (clean) | 0.171 [0.100, 0.292] | 0.171 [0.105, 0.315] | 0.261 [0.087, 0.435] | 0.240 [0.161, 0.414] | 0.5558 / 0.6379 | 0.194 [0.092, 0.384] | 0.191 [0.154, 0.251] | 0.162 [0.115, 0.239] |
| `Classical_LogReg_Flat6_raw` | raw | NO (clean) | 0.112 [0.052, 0.188] | 0.112 [0.062, 0.225] | 0.087 [0.000, 0.217] | 0.181 [0.119, 0.278] | 0.4589 / 0.5642 | 0.175 [0.026, 0.371] | 0.112 [0.067, 0.157] | 0.068 [0.032, 0.125] |
| `Classical_HGBDT_Flat6` | defended | NO (clean) | 0.179 [0.118, 0.278] | 0.179 [0.091, 0.279] | 0.261 [0.087, 0.435] | 0.297 [0.203, 0.431] | 0.5705 / 0.5389 | 0.171 [0.114, 0.262] | 0.191 [0.121, 0.316] | 0.239 [0.169, 0.425] |
| `Classical_HGBDT_Flat6_raw` | raw | NO (clean) | 0.185 [0.085, 0.321] | 0.185 [0.071, 0.337] | 0.304 [0.130, 0.478] | 0.284 [0.177, 0.389] | 0.4779 / 0.5853 | 0.208 [0.097, 0.340] | 0.171 [0.070, 0.320] | 0.162 [0.093, 0.379] |
| `Hierarchical_LogReg` | defended | NO (clean) | 0.164 [0.092, 0.292] | 0.164 [0.076, 0.302] | 0.261 [0.087, 0.435] | 0.223 [0.157, 0.372] | 0.5411 / 0.6421 | 0.213 [0.099, 0.407] | 0.194 [0.140, 0.277] | 0.231 [0.177, 0.323] |
| `Hierarchical_LogReg_raw` | raw | NO (clean) | 0.095 [0.054, 0.144] | 0.095 [0.060, 0.162] | 0.087 [0.000, 0.217] | 0.171 [0.111, 0.243] | 0.4653 / 0.5832 | 0.114 [0.015, 0.304] | 0.137 [0.092, 0.175] | 0.068 [0.032, 0.131] |
| `Hierarchical_HGBDT` | defended | NO (clean) | 0.179 [0.115, 0.270] | 0.179 [0.103, 0.264] | 0.304 [0.130, 0.478] | 0.274 [0.189, 0.381] | 0.5474 / 0.5832 | 0.175 [0.138, 0.214] | 0.191 [0.137, 0.288] | 0.205 [0.120, 0.392] |
| `Hierarchical_HGBDT_raw` | raw | NO (clean) | 0.147 [0.058, 0.270] | 0.147 [0.047, 0.289] | 0.261 [0.087, 0.435] | 0.236 [0.144, 0.323] | 0.4842 / 0.5789 | 0.175 [0.085, 0.258] | 0.164 [0.067, 0.300] | 0.120 [0.070, 0.273] |

## 2. Within-Product Known-SKU Freshness Accuracy (4F, 95% Cluster Bootstrap CIs)

| Model | Croissant Freshness | Soft Bun Freshness | White Sandwich Bread Freshness |
|---|---:|---:|---:|
| `Frozen_Gen5` | 0.942 [0.714, 0.977] | 0.843 [0.726, 0.915] | 0.924 [0.887, 1.000] |
| `Frozen_Gen5_raw` | 1.000 [1.000, 1.000] | 0.784 [0.608, 0.886] | 1.000 [1.000, 1.000] |
| `B_prime_finetune` | 0.953 [0.857, 0.966] | 0.739 [0.600, 0.867] | 0.909 [0.864, 1.000] |
| `C_prime_finetune` | 0.947 [0.937, 1.000] | 0.667 [0.527, 0.812] | 0.924 [0.887, 1.000] |
| `E_prime_finetune` | 0.947 [0.857, 0.966] | 0.640 [0.477, 0.814] | 0.924 [0.887, 1.000] |
| `Classical_LogReg_Flat6` | 0.605 [0.286, 0.727] | 0.850 [0.709, 0.913] | 0.439 [0.118, 0.785] |
| `Classical_LogReg_Flat6_raw` | 0.547 [0.286, 0.693] | 0.810 [0.667, 0.891] | 0.303 [0.059, 0.740] |
| `Classical_HGBDT_Flat6` | 0.442 [0.286, 0.602] | 0.824 [0.595, 0.980] | 0.348 [0.000, 0.783] |
| `Classical_HGBDT_Flat6_raw` | 0.537 [0.143, 0.727] | 0.856 [0.667, 0.984] | 0.341 [0.000, 0.809] |
| `Hierarchical_LogReg` | 0.647 [0.286, 0.830] | 0.856 [0.691, 0.938] | 0.386 [0.059, 0.792] |
| `Hierarchical_LogReg_raw` | 0.611 [0.286, 0.693] | 0.784 [0.628, 0.853] | 0.311 [0.000, 0.731] |
| `Hierarchical_HGBDT` | 0.542 [0.286, 0.716] | 0.869 [0.724, 1.000] | 0.311 [0.000, 0.757] |
| `Hierarchical_HGBDT_raw` | 0.532 [0.286, 0.750] | 0.856 [0.680, 0.975] | 0.326 [0.053, 0.753] |

## 3. Unseen Bakery, Batch & Operator Generalization Coverage

- **Unseen Batch:** `MEASURED` (`n_episodes=403`, `n_unseen_groups=4`)
- **Unseen Bakery:** `UNMEASURED (single_group)` (`train_groups=['UNKNOWN_BAKERY']`, `eval_groups=['UNKNOWN_BAKERY']`)
- **Unseen Operator:** `UNMEASURED (single_group)` (`train_groups=['UNKNOWN_OPERATOR']`, `eval_groups=['UNKNOWN_OPERATOR']`)

## 4. YC Section 11 Target Scorecard (4F Primary)

Targets: Product >= 90%, Freshness >= 80%, Six-Class >= 80%, Non-Bread Rejection >= 90% (real raw `.npz` ONLY; synthetic probes excluded), Bread Retention >= 85%.

| Model | Overlap | Real Non-Bread | Uncond Verdict | Uncond Pass (x/5) | Best Accepted Gate (tau) | Accepted Cov | Accepted 6-Cls | Accepted Pass (x/5) | Cert Eligible |
|---|---|---|---|---:|---|---:|---:|---:|---|
| `Frozen_Gen5` | YES | BLOCKED | **FAIL** | 2/5 | tau=0.9 | 0.3095 | 0.9524 | 3/5 | NO |
| `Frozen_Gen5_raw` | YES | BLOCKED | **FAIL** | 3/5 | tau=0.9 | 0.7095 | 0.9822 | 3/5 | NO |
| `B_prime_finetune` | YES | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.5558 | 0.8144 | 2/5 | NO |
| `C_prime_finetune` | YES | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.5137 | 0.8402 | 2/5 | NO |
| `E_prime_finetune` | YES | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.5558 | 0.8144 | 2/5 | NO |
| `Classical_LogReg_Flat6` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.8 | 0.1284 | 0.1967 | 0/5 | NO |
| `Classical_LogReg_Flat6_raw` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.0526 | 0.12 | 1/5 | NO |
| `Classical_HGBDT_Flat6` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.8 | 0.2442 | 0.1983 | 0/5 | NO |
| `Classical_HGBDT_Flat6_raw` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.1305 | 0.3065 | 0/5 | NO |
| `Hierarchical_LogReg` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.0105 | 0.4 | 0/5 | NO |
| `Hierarchical_LogReg_raw` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.5 | 0.5705 | 0.0996 | 0/5 | NO |
| `Hierarchical_HGBDT` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.8 | 0.1853 | 0.1932 | 0/5 | NO |
| `Hierarchical_HGBDT_raw` | NO | BLOCKED | **FAIL** | 1/5 | tau=0.9 | 0.0821 | 0.3077 | 0/5 | NO |

## 5. Non-Bread Open-Set Evaluation (P1-3)

- **P1-3 Status:** `BLOCKED` — P1-3 BLOCKED: No genuine raw .npz non-bread recordings discovered yet. Synthetic Gaussian-noise probes are non-qualifying and do NOT count toward YC Section 11 >=90% non-bread rejection or unlock a demo recommendation.
- **Valid Real Raw `.npz` Negatives:** `0` episodes across `0` specimen/batch clusters (rejected non-evidence files: `0`)
- **Synthetic Gaussian-Noise Probes:** Labelled `synthetic_gaussian_noise_probe_non_qualifying`; NEVER counted toward `>=90%` non-bread target or demo recommendation.

## 6. Honest Demo-Scope Recommendation

- **Recommended Scope:** `HOLD_DEMO_AND_COLLECT_PROSPECTIVE_DATA`
- **Promote Any Candidate?** `NO`
- **Evidence:** NO overlap-clean model meets YC Section 11 targets on batch-disjoint evaluation (best overlap-clean 6-class=0.1853, 3-SKU=0.2968, known-SKU freshness=0.6421). Overlap-flagged fine-tuned checkpoints (Frozen_Gen5 / B'/C'/E') owe their headline scores to 358/475 pre-cutoff overlap and degrade sharply on the 117 strictly unseen post-cutoff episodes. Native 2F is UNMEASURED (n=0), and unseen bakery / unseen operator generalization is UNMEASURED (single_group). RECOMMENDATION: Promote NO candidate; hold autonomous 6-class claims; collect Jan 1-3 prospective multi-bakery, multi-operator, native-2F, and real non-bread raw .npz batches (auto-reserved to prospective_eval_jan1_3) and re-run this exact single-command evaluation before locking demo scope.

## 7. Prospective Jan 1-3, 2027 Reservation Rule

- **Cutoff UTC:** `2027-01-01T00:00:00Z`
- **Reserved Split:** `prospective_eval_jan1_3` (`train_eligible_prospective_count=0`, `sticky_retained_count=0`)
- **Reserved Episodes / Groups:** `0` episodes across `0` `(batch_id, bakery, operator, device_mode)` groups.

