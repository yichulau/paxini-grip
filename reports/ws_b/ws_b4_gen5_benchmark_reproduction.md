# PaXini-Grip WS-B4 — Independent Frozen Gen 5 (`bakery_tacnet_v2.npz`) Benchmark Reproduction

- **Generated (UTC):** `2026-12-31T08:35:14+00:00`
- **HF Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Frozen Model:** `models/bakery_tacnet_v2.npz` (`888,676` bytes, SHA-256 `01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7`, unchanged=`True`)
- **Critical Scientific Finding:** The shipped frozen weights were refit on **100% of all `2,039` pre-cutoff GOLD episodes** (`<= 2026-12-30T07:05:07.558+00:00`) and memorize them at **`100.00%`** native-4F accuracy. Consequently, **a full 6-class uncontaminated evaluation of frozen Gen 5 is `UNKNOWN` at rev `f5e872b4`** — only **`200` post-cutoff episodes** in **1 class** (`soft_bun|verified_fresh`, batch `B20261229-LAPTOPV2-SOFT-FRESH-R2`) are genuinely unseen.

## 1. Benchmark Summary Table (Frozen `models/bakery_tacnet_v2.npz`)

| View / Evaluation Slice | `n` | Contamination Status | Bread ID Acc (3-SKU) | Blind Freshness Acc | Known-SKU Freshness Acc | Joint 6-Class Acc | Joint Macro-F1 | OOD Flag % | Med Latency |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claimed Meta (5F Spec-ID CV 4F — NOT frozen) | `2,039` | `SPECIMEN_ID_CV_NOT_FROZEN` | `80.24%` | `83.72%` | `89.06%` | `74.15%` | `73.42%` | `3.19%` | `UNKNOWN` |
| Claimed Meta (5F Spec-ID CV Top2-2F — NOT frozen) | `2,039` | `SPECIMEN_ID_CV_NOT_FROZEN` | `77.19%` | `80.77%` | `85.63%` | `69.20%` | `68.37%` | `0.98%` | `UNKNOWN` |
| **4F Native — Post-Cutoff UNSEEN (1-class)** | `200` | `UNSEEN_POST_CUTOFF` | `37.00%` | `67.50%` | `73.50%` | `33.50%` | `UNKNOWN` | `11.50%` | `1.11 ms` |
| 4F Native — Pre-Cutoff IN-SAMPLE (train pool) | `1,905` | `IN_SAMPLE_GEN5_TRAINING_POOL` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `1.08 ms` |
| 4F Native — All GOLD 4F (mixed) | `2,105` | `CONTAMINATED_MIXED` | `94.01%` | `96.91%` | `97.48%` | `93.68%` | `93.93%` | `1.09%` | `1.08 ms` |
| 3F Native — White Stale R1 (in-sample) | `134` | `IN_SAMPLE_GEN5_TRAINING_POOL` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `UNKNOWN` | `0.00%` | `1.10 ms` |
| **Sim-2F (`Index+Middle`) — Post-Cutoff UNSEEN (1-class)** | `200` | `UNSEEN_POST_CUTOFF` | `42.50%` | `57.00%` | `69.00%` | `32.50%` | `UNKNOWN` | `13.50%` | `1.12 ms` |
| Sim-2F (`Index+Middle`) — Pre-Cutoff IN-SAMPLE | `1,905` | `IN_SAMPLE_GEN5_TRAINING_POOL` | `88.77%` | `91.34%` | `94.80%` | `85.93%` | `85.12%` | `2.78%` | `1.09 ms` |
| Sim-2F (`Index+Middle`) — All GOLD 4F (mixed) | `2,105` | `CONTAMINATED_MIXED` | `84.37%` | `88.08%` | `92.35%` | `80.86%` | `80.59%` | `3.80%` | `1.10 ms` |
| **Sim-2F (`Top-2 Peak Fz`) — Post-Cutoff UNSEEN (1-class)** | `200` | `UNSEEN_POST_CUTOFF` | `38.00%` | `66.50%` | `69.50%` | `33.50%` | `UNKNOWN` | `8.00%` | `1.11 ms` |
| Sim-2F (`Top-2 Peak Fz`) — Pre-Cutoff IN-SAMPLE | `1,905` | `IN_SAMPLE_GEN5_TRAINING_POOL` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `1.08 ms` |
| **Real-2F — Factory Bakery 6-Class** | `0` | `UNMEASURED_NO_DATA` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |

## 2. Per-SKU Known-SKU Freshness Breakdown

| Slice | Croissant Freshness | Soft Bun Freshness | White Sandwich Bread Freshness |
| :--- | ---: | ---: | ---: |
| 4F Post-Cutoff UNSEEN (`n=200`) | `UNKNOWN` | `73.50%` | `UNKNOWN` |
| Sim-2F `Index+Middle` Post-Cutoff UNSEEN (`n=200`) | `UNKNOWN` | `69.00%` | `UNKNOWN` |
| Sim-2F `Top-2 Fz` Post-Cutoff UNSEEN (`n=200`) | `UNKNOWN` | `69.50%` | `UNKNOWN` |
| Sim-2F `Index+Middle` Pre-Cutoff IN-SAMPLE (`n=1,905`) | `97.00%` | `94.76%` | `91.86%` |
| Real-2F Factory Bakery 6-Class (`n=0`) | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |

## 3. Auxiliary Cross-Domain Real-2F Probe (`paper_bag_joint_391.zip`, `n = 145` Legacy Episodes)

Because **0** real-2F factory bakery episodes exist in the 151 shift zips (so official 6-class Real-2F metrics are strictly **`UNKNOWN`**), we also probed frozen Gen 5 on the `145` real-2F recordings from legacy `paper_bag_joint_391.zip` (`135` `Thumb-Tip,Index-Tip` + `10` `Ring-Tip,Little-Tip`, `0` overlap with Gen 5 training data):

- **Legacy Fresh Bread Transfer (`n = 130`: `62` `flaky_croissant` + `68` `fresh_soft_bun`, 0 stale, 0 white bread):** Bread ID Acc = `30.00%`, Blind Freshness Acc = `51.54%`, Known-SKU Freshness Acc = `47.69%`, Joint Acc = `22.31%`, Joint Macro-F1 = `25.94%`, OOD Flag Rate = `8.46%`.
- **Legacy Non-Bread Decoy OOD Gate (`fake_foam`, `n = 15`):** `1 / 15` (`6.67%`) flagged as `UNKNOWN` OOD.

