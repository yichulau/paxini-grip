# WS-D2 Experiment Evaluation Report (PROVISIONAL)

- **Generated UTC:** `2026-12-31T08:34:06+00:00`
- **Run ID:** `ws_d1_gen5_frozen_baseline`
- **Model Checkpoint:** `models/bakery_tacnet_v2.npz` (`tacnet_v2_spatial`, export `paxini_tacnet_v2_gen5`)
- **Dataset SHA-256 Fingerprint:** `926103f722b5b7ff99b33a25d997d961df558a07ee8f9026c49b1e84eafd38b1` (2239 eligible 6-class episodes, 2166 unique specimens)
- **Primary Split Manifest:** `provisional_specimen_seed42_5add710ff1` | **Split Status:** **PROVISIONAL** | **Evaluated Split:** `test`
- **Hypothesis:** Reproduce frozen Gen 5 TacNetV2 across 4F/2F views and record weakness baseline

> **PROVISIONAL METRICS NOTICE:** Every split-based metric below is **PROVISIONAL** (grouped by `physical_specimen_id`, plus secondary `session_id`/`device_id` splits where metadata permits) pending WS-B's final corrected grouped splits and frozen final holdout. No frozen `final_holdout` episodes were touched.

> **Disclosure:** Frozen Gen 5 checkpoint (bakery_tacnet_v2.npz) was previously trained on 2039 episodes from earlier snapshots of YiChuLau/paxini-paper-bag-tactile-91hz; scores on overlapping historical episodes reflect partially in-sample performance until WS-B isolates strictly prospective held-out specimens.
> **Disclosure:** Zero real 2-finger (n_fingers == 2) episodes exist in the eligible 6-class bakery dataset; `real_2f` is reported explicitly as unavailable (n=0).

## Primary Specimen-Grouped Split (`provisional_specimen_seed42_5add710ff1` / `test`) (PROVISIONAL)

| Finger View | N (Specimens) | Blind 3-SKU Acc / F1 | Blind Fresh Acc / F1 | Known-SKU Fresh Acc (Crois / Bun / White) | Joint 6-Class Acc / Macro-F1 | NLL / Brier / ECE | Hi-Conf Err (>=80%) | OOD FAR / AUROC | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4f` | 419 (406) | 94.0% / 93.7% | 95.7% / 95.7% | 96.2% (100.0% / 88.7% / 100.0%) | 92.8% / 92.9% | 0.265 / 0.100 / 0.0737 | 1.6% (6/388) | 0.5% / 0.937 | 1.19 |
| `sim_2f_strongest` | 447 (433) | 94.4% / 94.1% | 97.1% / 97.1% | 96.4% (100.0% / 88.7% / 100.0%) | 94.0% / 94.3% | 0.243 / 0.087 / 0.0684 | 1.2% (5/415) | 0.9% / 0.942 | 1.19 |
| `sim_2f_index_middle` | 447 (433) | 84.1% / 83.8% | 87.2% / 87.2% | 90.4% (95.6% / 85.9% / 89.0%) | 80.5% / 80.7% | 0.632 / 0.283 / 0.0355 | 6.4% (19/295) | 3.4% / 0.759 | 1.19 |
| `real_2f` | 0 | — | — | — | — | — | — | — | — |

## Secondary `session_id`-Grouped Split (`provisional_session_id_seed42_2cccb6800d`) (PROVISIONAL)

| Finger View | N (Specimens) | Blind 3-SKU Acc / F1 | Blind Fresh Acc / F1 | Known-SKU Fresh Acc (Crois / Bun / White) | Joint 6-Class Acc / Macro-F1 | NLL / Brier / ECE | Hi-Conf Err (>=80%) | OOD FAR / AUROC | Latency p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4f` | 911 (844) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% (100.0% / 100.0% / 100.0%) | 100.0% / 100.0% | 0.067 / 0.006 / 0.0639 | 0.0% (0/911) | 0.0% / 0.991 | 1.20 |
| `sim_2f_strongest` | 1045 (976) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% (100.0% / 100.0% / 100.0%) | 100.0% / 100.0% | 0.072 / 0.007 / 0.0691 | 0.0% (0/1045) | 0.0% / 0.992 | 1.20 |
| `sim_2f_index_middle` | 1045 (976) | 89.7% / 89.5% | 91.5% / 91.4% | 94.9% (96.8% / 93.8% / 93.8%) | 87.3% / 86.1% | 0.445 / 0.189 / 0.0509 | 3.3% (27/810) | 2.4% / 0.834 | 1.20 |
| `real_2f` | 0 | — | — | — | — | — | — | — | — |

## Secondary `device_id`-Grouped Split (PROVISIONAL)

- **Feasible:** `False` — Connected components under ('device_id', 'physical_specimen_id', 'raw_tactile_sha256', 'active_contact_tactile_sha256') collapsed to 1 component(s); cannot form disjoint train/test splits.

## Collection Waves Detected in Cached Dataset (PROVISIONAL)

| Wave ID | Dates | +Episodes | Cumulative Episodes | Unique Specimens (Cum) |
| :--- | :--- | ---: | ---: | ---: |
| `wave_0` | 2026-12-28 | +133 | 133 | 116 |
| `wave_1` | 2026-12-29 | +912 | 1045 | 976 |
| `wave_2` | 2026-12-30 | +1111 | 2156 | 2083 |
| `wave_3` | 2026-12-31 | +83 | 2239 | 2166 |

## Incremental Collection-Wave Progression (PROVISIONAL)

- **Split Status:** `PROVISIONAL` (Validation split: `provisional_specimen_seed42_5add710ff1` / `val`)
- **Frozen Gen 5 Baseline (`models/bakery_tacnet_v2.npz`):** 4F Acc=93.2%, F1=93.7%, ECE=0.0711 | Sim-2F(Strong) Acc=93.7% | Sim-2F(Idx+Mid) Acc=83.3%

_No collection waves recorded yet._
