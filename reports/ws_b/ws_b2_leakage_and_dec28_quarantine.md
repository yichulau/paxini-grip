# PaXini-Grip WS-B2 — Physical-Specimen Leakage Audit, Dec 28 Dispute Quarantine & Evaluation Partitions

- **Generated (UTC):** `2026-12-31T09:00:57+00:00`
- **HF Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Total Audited GOLD Episodes:** `2,239`

## 1. Identified P0 Leakage Channels

- **`L1_specimen_counter_vs_physical_loaf` (P0_CRITICAL):** physical_specimen_id auto-increments on every accepted pinch at median 4.81s spacing; no physical loaf_id exists. Grouping CV solely by physical_specimen_id (as in Gen 5 train_tacnet_v2.py) splits consecutive 5-second pinches from the exact same loaf, batch, and calibration across train and validation.
- **`L2_single_class_calibration_and_tare_drift` (P0_CRITICAL):** 107/110 (97.3%) GOLD calibrations contain strictly ONE bread class, and 14/14 batches contain strictly ONE class. Any resting baseline offset or sensor drift acts as a near-deterministic class shortcut under specimen-ID CV.
- **`L3_cross_device_specimen_id_collision_dec28` (P0_HIGH):** 60 physical_specimen_ids collide across glove_win_01, glove_win_02, and glove_win_03 in un-namespaced B20261228-* batches (recorded Dec 28 and Dec 29 morning before commit b9afec2).
- **`L4_3f_missing_ring_tip_single_class_confound` (P0_HIGH):** 100% of GOLD 3-finger recordings (134/134) belong to ONE class (white_sandwich_bread|verified_stale, batch B20261229-LAPTOPV2-WHITE-STALE-R1, missing Ring-Tip); 2 additional 4F recordings sharing physical_specimen_ids with 3F episodes are atomically co-quarantined (136 total quarantined).
- **`L5_gen5_full_pool_training_contamination` (P0_HIGH):** Frozen models/bakery_tacnet_v2.npz was trained on 100% of the 2,039 pre-cutoff GOLD episodes (<= 2026-12-30T07:05:07.558+00:00). Only 200 post-cutoff episodes (all in 1 class: soft_bun|verified_fresh, batch R2) remain uncontaminated for frozen-model testing.

## 2. Physical Specimen ID Collision Audit

- **Unique `physical_specimen_id` in GOLD:** `2,166` (across `2,239` recordings)
- **Cross-device colliding specimen IDs (Dec 28 un-namespaced schedule):** `60` IDs (`+67` colliding recordings)
- **Same-device duplicate specimen IDs (`B20261229-LAPTOPV2-*`):** `6` IDs (`+6` duplicate recordings — kept atomic in partition manifests)

## 3. Dec 28 Label Dispute & Quarantine Evidence (`n = 228` GOLD Quarantined)

All `228` GOLD recordings from the un-namespaced `B20261228-*` schedule (`133` on `2026-12-28` + `95` on `2026-12-29` morning `02:09–02:51 UTC` before commit `b9afec2`) are quarantined due to cross-device specimen collisions, pre-hardware-tare/pre-QC-fix sensor regime, non-canonical `Thumb-Tip` layout (`78` eps), zero croissant coverage, and severe empirical label disagreement when scored by a clean classifier trained solely on `B20261229-LAPTOPV2-*` 4F data:

| Batch | Date | Device | `n` | Labeled Class | Ref RF Joint | Ref RF SKU | Ref RF Fresh | Ref LR Fresh | Med Compliance | Top Ref RF Predictions |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `B20261228-SOFT-FRESH` | `2026-12-28` | `glove_win_01` | `5` | `soft_bun|verified_fresh` | `60.0%` | `80.0%` | `80.0%` | `60.0%` | `27.3` | `{"soft_bun|verified_fresh": 3, "white_sandwich_bread|verified_fresh": 1, "soft_bun|verified_stale": 1}` |
| `B20261228-SOFT-FRESH` | `2026-12-28` | `glove_win_02` | `45` | `soft_bun|verified_fresh` | `51.1%` | `55.6%` | `73.3%` | `57.8%` | `39.5` | `{"soft_bun|verified_fresh": 23, "white_sandwich_bread|verified_fresh": 9, "croissant|verified_stale": 7}` |
| `B20261228-SOFT-FRESH` | `2026-12-28` | `glove_win_02` | `5` | `soft_bun|verified_fresh` | `80.0%` | `80.0%` | `80.0%` | `60.0%` | `54.4` | `{"soft_bun|verified_fresh": 4, "croissant|verified_stale": 1}` |
| `B20261228-SOFT-FRESH` | `2026-12-28` | `glove_win_03` | `5` | `soft_bun|verified_fresh` | `40.0%` | `40.0%` | `60.0%` | `40.0%` | `24.3` | `{"soft_bun|verified_fresh": 2, "white_sandwich_bread|verified_stale": 1, "croissant|verified_stale": 1}` |
| `B20261228-SOFT-STALE` | `2026-12-28` | `glove_win_01` | `5` | `soft_bun|verified_stale` | `20.0%` | `20.0%` | `80.0%` | `60.0%` | `23.3` | `{"croissant|verified_stale": 3, "soft_bun|verified_stale": 1, "white_sandwich_bread|verified_fresh": 1}` |
| `B20261228-SOFT-STALE` | `2026-12-29` | `glove_win_02` | `50` | `soft_bun|verified_stale` | `2.0%` | `82.0%` | `14.0%` | `18.0%` | `31.2` | `{"soft_bun|verified_fresh": 40, "white_sandwich_bread|verified_stale": 6, "white_sandwich_bread|verified_fresh": 2}` |
| `B20261228-WHITE-FRESH` | `2026-12-28` | `glove_win_01` | `50` | `white_sandwich_bread|verified_fresh` | `12.0%` | `14.0%` | `60.0%` | `60.0%` | `31.2` | `{"soft_bun|verified_fresh": 20, "croissant|verified_stale": 15, "white_sandwich_bread|verified_fresh": 6}` |
| `B20261228-WHITE-FRESH` | `2026-12-28` | `glove_win_02` | `7` | `white_sandwich_bread|verified_fresh` | `14.3%` | `28.6%` | `57.1%` | `57.1%` | `42.9` | `{"soft_bun|verified_fresh": 3, "croissant|verified_stale": 2, "white_sandwich_bread|verified_stale": 1}` |
| `B20261228-WHITE-FRESH` | `2026-12-29` | `glove_win_02` | `45` | `white_sandwich_bread|verified_fresh` | `15.6%` | `26.7%` | `82.2%` | `64.4%` | `40.5` | `{"soft_bun|verified_fresh": 29, "white_sandwich_bread|verified_fresh": 7, "white_sandwich_bread|verified_stale": 5}` |
| `B20261228-WHITE-STALE` | `2026-12-28` | `glove_win_01` | `3` | `white_sandwich_bread|verified_stale` | `0.0%` | `33.3%` | `66.7%` | `100.0%` | `15.5` | `{"croissant|verified_stale": 1, "soft_bun|verified_stale": 1, "white_sandwich_bread|verified_fresh": 1}` |
| `B20261228-WHITE-STALE` | `2026-12-28` | `glove_win_01` | `8` | `white_sandwich_bread|verified_stale` | `0.0%` | `12.5%` | `37.5%` | `25.0%` | `28.1` | `{"croissant|verified_stale": 3, "soft_bun|verified_fresh": 3, "croissant|verified_fresh": 1}` |

**Key Smoking Gun:** `B20261228-SOFT-STALE` (`2026-12-29`, `glove_win_02`, `n=50`) exhibits only `2.0%` joint agreement and `20.0%` RF / `18.0%` LR freshness agreement with `B20261229-LAPTOPV2-*` (`40/50` predicted `soft_bun|verified_fresh`, median compliance `31.2 mm²/N` matching fresh soft bun rather than stale `19.9 mm²/N`). `B20261228-WHITE-FRESH` (`n=102`) shows only `14–22%` SKU agreement with `B20261229-LAPTOPV2-WHITE-FRESH-R1`.

Additionally, all **`134`** GOLD 3-finger recordings (`Index,Middle,Little`, missing `Ring-Tip`) in `B20261229-LAPTOPV2-WHITE-STALE-R1` plus **`2`** colliding 4-finger recordings sharing the same `physical_specimen_id` (`136` total) are atomically isolated in `quarantined_3f_hardware_confound` so zero specimen IDs cross bucket boundaries.

## 4. Emitted Conservative Grouped Evaluation Partition Manifests

### Manifest A: `partition_6class_conservative_f5e872b4.json` (100% of `2,239` GOLD accounted for)

- **`train`:** `890` | **`independent_val`:** `475` | **`untouched_final_holdout`:** `440` | **`embargo_buffer`:** `70` | **`quarantined_dec28_disputed`:** `228` | **`quarantined_3f_hardware_confound`:** `136`
- **Zero-leakage assertions passed across ALL 6 buckets:** `0` overlapping `raw_tactile_sha256`, `0` overlapping `active_contact_tactile_sha256`, `0` overlapping `physical_specimen_id` across all 6 buckets, and `0` train-vs-eval `batch_id`/`calibration_id` overlap on all 4 multi-batch classes.

| Class | Train | Indep Val | Final Holdout | Embargo | Train vs Eval Isolation | Val vs Holdout Isolation |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `croissant|verified_fresh` | `200` | `95` | `95` | `10` | `BATCH_DATE_AND_CALIBRATION_DISJOINT` | `WITHIN_R2_CHRONO_BLOCK_WITH_EMBARGO` |
| `croissant|verified_stale` | `200` | `95` | `95` | `10` | `BATCH_DATE_AND_CALIBRATION_DISJOINT` | `WITHIN_R2_CHRONO_BLOCK_WITH_EMBARGO` |
| `soft_bun|verified_fresh` | `200` | `117` | `83` | `0` | `BATCH_DATE_AND_CALIBRATION_DISJOINT` | `DATE_AND_CALIBRATION_DISJOINT` |
| `soft_bun|verified_stale` | `108` | `36` | `36` | `20` | `SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO` | `SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO` |
| `white_sandwich_bread|verified_fresh` | `108` | `36` | `36` | `20` | `SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO` | `SINGLE_BATCH_CHRONO_BLOCK_WITH_EMBARGO` |
| `white_sandwich_bread|verified_stale` | `74` | `96` | `95` | `10` | `BATCH_DATE_AND_CALIBRATION_DISJOINT` | `WITHIN_R2_CHRONO_BLOCK_WITH_EMBARGO` |

### Manifest B: `partition_4class_strict_batch_disjoint_f5e872b4.json` (Zero-Compromise Batch/Date/Calibration Disjoint)

- Covers the 4 classes with `>= 2` clean 4F `LAPTOPV2` batches (`croissant|verified_fresh`, `croissant|verified_stale`, `soft_bun|verified_fresh`, `white_sandwich_bread|verified_stale`): **`train = 674`** (all Dec 29 `R1`), **`independent_val = 403`** (`R2`), **`untouched_final_holdout = 368`** (`R2`), **`embargo = 30`**.
- **P0 Collection Requirement:** `soft_bun|verified_stale` and `white_sandwich_bread|verified_fresh` each have only **1** clean `LAPTOPV2` batch at rev `f5e872b4`. Collect `>= 2` independent new batches on separate days/gloves for both classes before certifying 6-class batch-disjoint performance.

