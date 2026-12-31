# WS-B Consolidated Report — Dataset Integrity & Scientific Evaluation (`PAXINI-CES-ML-001`)

- **Pinned Dataset:** `YiChuLau/paxini-paper-bag-tactile-91hz` @ revision `f5e872b406ffda029930e7fd7c828658adadd386` (`151` shift archives + `1` legacy `391.zip` = `152` archives)
- **Frozen Model Audited:** `models/bakery_tacnet_v2.npz` (SHA-256 `01bee60782b91015…`, verified unmodified)
- **Immutable 6-Class Partition Manifest SHA-256:** `a480876480656f462a46cfc4dde08d143fc9f9518da2bb131654e1dfad3d675c`

## Executive Verdict & Key Quantitative Findings

1. **WS-B1 Count Reconciliation & Lightsail Sync ([ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md)):** `3,707` unique shift recordings (`2,239` GOLD [`60.40%`], `1,450` REVIEW, `18` REJECTED — reconciling handoff `3,706`/`17` by `+1` 3F REJECTED). Reconciles Lightsail's fixed sync totals exactly: **`152` archives** (`151` shift + `1` `paper_bag_joint_391.zip`), **`68,523`** cumulative raw episode manifest rows, **`2,630`** deduplicated GOLD episodes (`2,239` shift + `391` legacy), and **`2,260`** specimens (`2,166` shift + `94` legacy) vs Gen 5's `2,039` pre-cutoff episodes / `1,969` specimens.
2. **WS-B2 Leakage, Dec 28 Quarantine & Provenance Categories A–E ([ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md), [manifests/correction_manifest_f5e872b4.json](manifests/correction_manifest_f5e872b4.json)):** `physical_specimen_id` auto-increments every `4.3–8.2 s` (no loaf ID), `107/110` calibrations are single-class, and `60` specimen IDs collide across devices on Dec 28. All `2,239` GOLD recordings are non-destructively classified into YC Provenance Categories **A–E** (`raw_files_deleted=0`, `raw_labels_overwritten=0`): **A** (`1,467` multi-batch clean 4F), **B** (`400` single-batch clean 4F), **C** (`10` same-device duplicate IDs kept atomic), **D** (`134` 3F missing Ring-Tip quarantined), **E** (`228` Dec 28 un-namespaced/disputed quarantined).
   - Immutable 6-Class Conservative Manifest ([manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json)): `train=892`, `independent_val=475`, `untouched_final_holdout=440`, `embargo=70`.
   - 4-Class Strict Batch-Disjoint Manifest ([manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json)): `train=676` (Dec 29 R1), `independent_val=403` (R2), `untouched_final_holdout=368` (R2).
3. **WS-B3 Confounding & Bias Baselines ([ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md)):** **`97/97` (`100.0%`)** of Dec 29–31 shifts came from `glove_win_02`. Under Gen 5's specimen-ID 5-fold CV, non-tactile shortcuts achieve **`100.0%`** (`timestamp 1-NN`), **`98.1%`** (`calibration_id`), and **`68.4%`** (`resting zero-load baseline offset` with ZERO bread squeeze!). Under strict batch-disjoint `R1 -> R2` (4-class), resting-offset accuracy drops `-50.2 pp` to **`23.0%`**, and collector-masked physics drops `-42.2 pp` (`66.5%` → **`24.4%`**).
4. **WS-B4 Frozen Gen 5 Reproduction & Protocols A–I Matrix ([ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md), [ws_b4_protocols_a_to_i.md](ws_b4_protocols_a_to_i.md)):** Frozen `models/bakery_tacnet_v2.npz` memorizes its `1,905` pre-cutoff 4F training episodes at **`100.00%`**. Full 6-class uncontaminated evaluation is **`UNKNOWN`** (5/6 classes contaminated). On the ONLY strictly unseen post-cutoff slice (`n=200`, `soft_bun|verified_fresh`), accuracy drops to **`33.50%`** joint / **`37.00%`** SKU / **`67.50%`** blind freshness (4F) and **`32.50%`** joint / **`42.50%`** SKU / **`57.00%`** blind freshness (`Index+Middle` sim-2F). Protocols **E (Real-2F)**, **F (Cross-Device)**, **G (Cross-Operator)**, **H (Cross-Bakery)**, and **I (Multi-Touch Factory 6-Class)** are strictly **`UNKNOWN`** (`5/9` protocols unsupported at rev `f5e872b4`).

## Artifacts Generated

| Deliverable | Markdown Report | Machine-Readable JSON |
| :--- | :--- | :--- |
| WS-B1 Count Reconciliation, QC & Lightsail Sync | [ws_b1_reconcile_counts.md](ws_b1_reconcile_counts.md) | [ws_b1_reconcile_counts.json](ws_b1_reconcile_counts.json) |
| WS-B2 Leakage Audit & Dec 28 Quarantine | [ws_b2_leakage_and_dec28_quarantine.md](ws_b2_leakage_and_dec28_quarantine.md) | [ws_b2_leakage_and_dec28_quarantine.json](ws_b2_leakage_and_dec28_quarantine.json) |
| WS-B2 Provenance Categories A–E & Correction Manifest | — | [manifests/correction_manifest_f5e872b4.json](manifests/correction_manifest_f5e872b4.json) |
| WS-B2 Partition Manifest A (6-Class, Immutable) | — | [manifests/partition_6class_conservative_f5e872b4.json](manifests/partition_6class_conservative_f5e872b4.json) |
| WS-B2 Partition Manifest B (4-Class Strict) | — | [manifests/partition_4class_strict_batch_disjoint_f5e872b4.json](manifests/partition_4class_strict_batch_disjoint_f5e872b4.json) |
| WS-B3 Confounding & Bias Baselines | [ws_b3_confounding_and_bias_baselines.md](ws_b3_confounding_and_bias_baselines.md) | [ws_b3_confounding_and_bias_baselines.json](ws_b3_confounding_and_bias_baselines.json) |
| WS-B4 Frozen Gen 5 Reproduction | [ws_b4_gen5_benchmark_reproduction.md](ws_b4_gen5_benchmark_reproduction.md) | [ws_b4_gen5_benchmark_reproduction.json](ws_b4_gen5_benchmark_reproduction.json) |
| WS-B4 Explicit Evaluation Protocols A–I Matrix | [ws_b4_protocols_a_to_i.md](ws_b4_protocols_a_to_i.md) | [ws_b4_protocols_a_to_i.json](ws_b4_protocols_a_to_i.json) |

