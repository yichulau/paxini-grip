# PAXINI-CES-ML-001 (WS-D) Verified Round 2 Leaderboard (f5e872b4)
- **WS-B Primary Split SHA-256:** `2570726190c51a5368a59fa7554a19eac85cf35b0d4ddf42c1e68700baddc282` (`train=890`, `independent_val=475`, `untouched_final_holdout=440` FROZEN)
- **WS-B Strict 4-Class SHA-256:** `3750feaa0fc5d9cdf75cb13a8c00bd53c18f849653f84d7793bead094191a508` (`train=674`, `independent_val=403`)
- **Shortcut Defences:** Per-episode resting calibration-baseline subtraction + contact-free frame removal + recomputed contact metrics (`ZERO-CONTACT ABLATION` verified)
- **Real-2F:** `n=0 (UNKNOWN)` — ALL 2F metrics below are strictly `simulated 2F (Index-Tip + Middle-Tip by name)`

## 1. Zero-Contact Resting-Frame Ablation (BEFORE vs AFTER Shortcut Defences)
| Condition | Specimen-CV 6-Cls | Specimen-CV 4-Cls | Conservative 6-Cls Val | Strict 4-Cls Batch-Disjoint | Max Abs Feature |
|---|---:|---:|---:|---:|---:|
| **BEFORE defences (raw resting)** | 0.9201 | 0.9266 | 0.1095 | 0.1365 | 7.5 |
| **AFTER defences (baseline-sub + trimmed)** | 0.2322 | 0.2943 | 0.2 | 0.2357 | 0.0 |

## 2. Primary Conservative 6-Class, Strict 4-Class Batch-Disjoint & Secondary Specimen-CV
| Candidate | Init | Ep | Final Tr / Va Loss | **Primary 6-Cls 4F (Acc/F1)** | **Primary 6-Cls Sim-2F I+M (Acc/F1)** | **Strict 4-Cls 4F / I+M** | Secondary Spec-CV 4F / I+M | Parity |
|---|---|---:|---|---|---|---|---|---|
| **A_prime** | scratch | 140 | 0.1812 / 3.043 | **0.16 / 0.1498** | **0.16 / 0.1382** | 0.2233 / 0.2655 | 0.7832 / 0.6755 | 2.98e-06 |
| **B_prime_scratch** | scratch | 140 | 0.2143 / 3.0122 | **0.1853 / 0.177** | **0.1747 / 0.1559** | 0.2208 / 0.2184 | 0.8037 / 0.6791 | 5.19e-06 |
| **C_prime_scratch** | scratch | 140 | 0.2343 / 3.1795 | **0.1326 / 0.1279** | **0.1768 / 0.1751** | 0.1588 / 0.2159 | 0.5773 / 0.7516 | 3.34e-06 |
| **D_prime_scratch** | scratch | 140 | 0.1395 / 3.1055 | **0.1811 / 0.1736** | **0.16 / 0.1697** | 0.206 / 0.2208 | 0.8227 / 0.7099 | 3.49e-06 |
| **E_prime_scratch** | scratch | 140 | 0.2147 / 3.0521 | **0.1579 / 0.1525** | **0.1579 / 0.1524** | 0.2134 / 0.2159 | 0.7802 / 0.759 | 4.11e-06 |
| **B_prime_finetune** | finetune_gen5 | 45 | 0.2227 / 1.1576 | **0.64 / 0.6443** | **0.5347 / 0.5277** | 0.6154 / 0.5633 | 0.9143 / 0.77 | 6.79e-06 |
| **C_prime_finetune** | finetune_gen5 | 45 | 0.2873 / 1.6535 | **0.6063 / 0.6057** | **0.4842 / 0.4719** | 0.5682 / 0.4988 | 0.8593 / 0.7927 | 4.29e-06 |
| **D_prime_finetune** | finetune_gen5 | 45 | 0.1813 / 1.6195 | **0.5242 / 0.5326** | **0.4358 / 0.4328** | 0.5136 / 0.4864 | 0.8982 / 0.7707 | 5.96e-06 |
| **E_prime_finetune** | finetune_gen5 | 45 | 0.2368 / 1.319 | **0.6 / 0.5994** | **0.4884 / 0.4769** | 0.5707 / 0.5136 | 0.9099 / 0.811 | 6.44e-06 |

## 3. Open-Set Synthetic Empty-Pinch Rejection (n=20) & Held-Out Sim-2F I+M Bread Retention
| Candidate | OOD Thr | Empty OOD Flag | Empty Reject (`OOD or c<0.80`) | Empty Mean Conf / Margin | Bread Retention (`not OOD`) | Bread Retention (`not OOD & c>=0.80`) | Acc on Retained |
|---|---:|---:|---:|---|---:|---:|---:|
| **Frozen_Gen5 (defended)** | 21.3335 | 0.3 | 0.4 | 0.85 / 0.7537 | 0.9284 | 0.3705 | 0.8182 |
| **A_prime** | 10.8508 | 0.05 | 0.35 | 0.8221 / 0.7345 | 0.9663 | 0.3895 | 0.1568 |
| **B_prime_scratch** | 8.8779 | 0.8 | 0.9 | 0.8915 / 0.851 | 0.96 | 0.3263 | 0.1548 |
| **C_prime_scratch** | 22.2853 | 0.0 | 0.45 | 0.7668 / 0.6562 | 0.9558 | 0.4337 | 0.1942 |
| **D_prime_scratch** | 10.5883 | 0.4 | 0.75 | 0.7107 / 0.5639 | 0.9116 | 0.3895 | 0.1838 |
| **E_prime_scratch** | 23.4995 | 0.0 | 0.1 | 0.8655 / 0.7911 | 0.9221 | 0.4021 | 0.1728 |
| **B_prime_finetune** | 7.8594 | 0.9 | 0.9 | 0.9347 / 0.8829 | 0.9537 | 0.5663 | 0.6394 |
| **C_prime_finetune** | 9.4917 | 0.35 | 0.5 | 0.9157 / 0.8759 | 0.9095 | 0.4884 | 0.6336 |
| **D_prime_finetune** | 8.5783 | 0.6 | 0.7 | 0.9293 / 0.8753 | 0.9284 | 0.5368 | 0.5255 |
| **E_prime_finetune** | 10.5222 | 0.3 | 0.35 | 0.9486 / 0.9178 | 0.8842 | 0.5916 | 0.6014 |
