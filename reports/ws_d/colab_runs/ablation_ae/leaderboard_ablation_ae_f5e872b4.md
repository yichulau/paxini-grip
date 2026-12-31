# PAXINI-CES-ML-001 — A–E Fixed `Index-Tip + Middle-Tip` (Strictly By Name) GPU Ablation (f5e872b4)
- **Protocol:** EXPLORATORY (pre-WS-B provisional 5-fold StratifiedGroupKFold by physical_specimen_id)
- **HF Revision:** `f5e872b406ffda029930e7fd7c828658adadd386` | **SHA-256 Fingerprint:** `4d410decd6f5ff8c3828c32efae8778ec3147a6d139d21775ba880c514a79f64`
- **Episodes:** `2239` (`2166` unique specimen IDs) | **0 genuine 2F episodes — ALL 2F metrics below are `simulated 2F`**
- **Best Fixed-Pair Candidate:** **`C` (`C_fixed_index_middle`)** -> exported to `best_fixed_pair_tacnet_v2.npz`

| Cand | Strategy | 4F Joint / F1 | 4F 3-SKU / BlindFr / KnownFr | Simulated 2F (I+M by-name) Joint / F1 | Sim-2F (I+M) 3-SKU / BlindFr / KnownFr | Simulated 2F (Top-2) Joint / F1 | Sim-2F (I+M) ECE / Brier / NLL | CPU ms | Parity |
|---|---|---|---|---|---|---|---|---|---|
| **A** | A_frozen_gen5 | 0.9406 / 0.9425 | 0.9437 / 0.971 / 0.9763 | **0.8133 / 0.8125** | 0.849 / 0.8848 / 0.9245 | 0.9406 / 0.9432 | 0.046 / 0.2682 / 0.598 | 5.0381 | N/A (frozen) |
| **B** | B_strongest_top2 | 0.7258 / 0.7243 | 0.7838 / 0.8339 / 0.8834 | **0.5444 / 0.5355** | 0.6414 / 0.7186 / 0.7937 | 0.6883 / 0.6837 | 0.1221 / 0.6303 / 1.3203 | 5.2234 | 3.04e-06 |
| **C** | C_fixed_index_middle | 0.4386 / 0.4292 | 0.5529 / 0.6503 / 0.7432 | **0.6905 / 0.6897** | 0.7664 / 0.8017 / 0.8548 | 0.4672 / 0.4572 | 0.0211 / 0.4344 / 0.9204 | 5.3103 | 5.19e-06 |
| **D** | D_random_missing_finger | 0.7115 / 0.7071 | 0.7758 / 0.8151 / 0.8776 | **0.5842 / 0.5785** | 0.6798 / 0.7423 / 0.8164 | 0.6449 / 0.6377 | 0.0613 / 0.5529 / 1.1486 | 5.0736 | 5.90e-06 |
| **E** | E_combined_full_plus_im | 0.7066 / 0.7039 | 0.7794 / 0.8173 / 0.8745 | **0.6798 / 0.6746** | 0.753 / 0.7946 / 0.8589 | 0.6128 / 0.5929 | 0.0278 / 0.4522 / 0.9525 | 5.1201 | 1.67e-06 |
