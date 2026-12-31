# PaXini-Grip WS-B4 — Explicit Evaluation Protocols A–I Matrix

- **Generated (UTC):** `2026-12-31T09:02:15+00:00`
- **HF Dataset Revision:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Frozen Model SHA-256:** `01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7` (`models/bakery_tacnet_v2.npz`, unmodified)
- **Reporting Policy:** Simulated-2F (**Protocol D**) and Real-2F (**Protocol E**) are strictly separated. Any protocol or metric unsupported by rev `f5e872b4` is marked **`UNKNOWN`**.

## Protocols A–I Summary Table

| Protocol | Evaluation Regime | Finger View | Supported at `f5e872b4`? | Frozen Gen 5 Uncontaminated Result | Reference / Baseline Evidence | Scientific Status |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| **A** | Specimen-ID 5-Fold CV (Leaked / Confounded Historical Baseline) | `4F_NATIVE_AND_SIM2F_TOP2` | `YES` | Not frozen (meta CV: `74.15%` 4F / `69.20%` Sim-2F; frozen in-sample = `100.00%`) | Timestamp 1-NN `100.0%`, Cal ID `98.1%`, Zero-load taxels `73.6%` | `INVALID_LEAKED_CONFOUNDED` |
| **B** | Conservative 6-Class Chronological + Embargo Holdout (Manifest A, Native 4F) | `4F_NATIVE` | `YES` | `UNKNOWN` (5/6 holdout classes pre-cutoff contaminated) | Fresh masked physics RF: `25.7%` joint; Zero-load taxels: `11.6%` | `PARTIALLY_SUPPORTED_2_SINGLE_BATCH_CLASSES` |
| **C** | Strict Batch + Date + Calibration Disjoint (Manifest B R1->R2 & Post-Cutoff Unseen, Native 4F) | `4F_NATIVE` | `YES` | Full 4-cls: `UNKNOWN`; 1-cls unseen (`n=200`): Joint `33.50%`, SKU `37.00%`, Blind Fr `67.50%`, Known-SKU Fr `73.50%`, Macro-F1 `UNKNOWN` | Fresh masked physics RF `R1→R2`: `23.4%`; Zero-load taxels: `13.8%` | `STRICT_BATCH_DISJOINT_4CLASS_AND_1CLASS_UNSEEN_FROZEN` |
| **D** | Simulated-2F (Index-Tip + Middle-Tip & Top-2 Peak-Fz Crops of Native 4F — Separate from Real-2F) | `SIMULATED_2F_ONLY` | `YES` | Full 6-cls: `UNKNOWN`; 1-cls unseen (`n=200`): `Index+Middle` Joint `32.50%` / SKU `42.50%` / Blind Fr `57.00%`; `Top-2 Fz` Joint `33.50%` / Blind Fr `66.50%`; Macro-F1 `UNKNOWN` | Pre-cutoff in-sample `Index+Middle` = `85.93%` (Sim-2F ONLY) | `SIMULATED_PROXY_ONLY_NEVER_CONFLATE_WITH_REAL_2F` |
| **E** | Real-2F Native 2-Finger Glove Evaluation (Strictly Separate from Simulated-2F) | `REAL_2F_HARDWARE_ONLY` | `NO` | `UNKNOWN` (`n = 0` factory bakery real-2F episodes) | Aux legacy `391.zip` (`n=130` fresh-only, non-equivalent): Joint `22.31%`, SKU `30.00%`, Decoy OOD `6.67%` | `UNSUPPORTED_NO_6CLASS_REAL_2F_DATA` |
| **F** | Cross-Device / Cross-Glove Hardware Generalization | `4F_NATIVE` | `NO` | `UNKNOWN` | 97/97 (100.0%) of clean Dec 29-31 shifts and 2,106/2,106 (100.0%) of Dec 29-31 GOLD episodes come from ONE device (glove_win_02); glove_win_01 (71) and glove_win_03 (5) exist only in quarantined Dec 28 data with 0 croissants, and physical glove serial/UID is untracked. | `UNSUPPORTED_SINGLE_DEVICE_CONCENTRATION` |
| **G** | Cross-Operator Generalization (Held-Out Human Operator) | `4F_NATIVE` | `NO` | `UNKNOWN` | operator_id == worker_id == device_id on 3,707/3,707 (100.0%) recordings; zero independent human operator pseudonyms are tracked. | `UNSUPPORTED_UNTRACKED_OPERATORS` |
| **H** | Cross-Bakery / Cross-Site & Multi-Loaf Generalization | `4F_NATIVE` | `NO` | `UNKNOWN` | site_id is hardcoded 'bakery_line_a' on 100% of shift recordings; notes and verified_by are empty on 100%; no physical loaf_id exists. | `UNSUPPORTED_SINGLE_SITE_NO_LOAF_ID` |
| **I** | Multi-Touch Voting / Active Exploration / Online Adaptation (Factory 6-Class) | `4F_AND_2F` | `NO` | `UNKNOWN` | Factory shift archives do not record exploration_id or physical loaf_id to group multi-touch sequences on distinct unseen loaves across all 6 classes (and 5/6 classes are training-contaminated in frozen Gen 5). | `UNSUPPORTED_NO_MULTI_TOUCH_LOAF_GROUPS` |

## Protocol Verdicts & Unblocking Collection Requirements

- **Protocol A (Specimen-ID 5-Fold CV (Leaked / Confounded Historical Baseline)):** INVALID for generalization claims: splits consecutive ~5s pinches from the same loaf/batch/calibration across folds; non-tactile timestamp (100.0%), calibration_id (98.1%), and zero-load resting taxels (73.6%/82.0%) match or exceed Gen 5's claimed 74.15%.
- **Protocol B (Conservative 6-Class Chronological + Embargo Holdout (Manifest A, Native 4F)):** Cleanest 6-class split possible at rev f5e872b4 (quarantines Dec 28 & 3F); valid for training fresh models from scratch, with single-batch caveat on soft_bun|verified_stale and white_sandwich_bread|verified_fresh.
- **Protocol C (Strict Batch + Date + Calibration Disjoint (Manifest B R1->R2 & Post-Cutoff Unseen, Native 4F)):** Gold-standard batch/date/calibration-disjoint evaluation on the 4 multi-batch classes. Exposes severe domain shift: frozen Gen 5 drops to 33.50% joint / 37.00% SKU / 67.50% blind freshness on the 200 unseen post-cutoff soft_bun|verified_fresh episodes; resting taxel baseline collapses -67.7 pp to 14.3%.
- **Protocol D (Simulated-2F (Index-Tip + Middle-Tip & Top-2 Peak-Fz Crops of Native 4F — Separate from Real-2F)):** Simulated-2F ONLY (cropped from 4-finger recordings). Strictly separate from real 2-finger hardware. Unseen post-cutoff Index+Middle accuracy is 32.50% joint / 42.50% SKU / 57.00% blind freshness (n=200, 1 class); full 6-class uncontaminated Sim-2F is UNKNOWN.
- **Protocol E (Real-2F Native 2-Finger Glove Evaluation (Strictly Separate from Simulated-2F)):** UNKNOWN: 0 real 2-finger factory bakery recordings exist in the 151 shift archives at rev f5e872b4. Simulated-2F (Protocol D) MUST NEVER be reported as Real-2F.
- **Protocol F (Cross-Device / Cross-Glove Hardware Generalization):** UNKNOWN: requires multi-glove collection across >= 2 distinct physical GEN4 boards on all 6 classes.
- **Protocol G (Cross-Operator Generalization (Held-Out Human Operator)):** UNKNOWN: requires distinct human operator pseudonyms logged per shift across >= 2 operators.
- **Protocol H (Cross-Bakery / Cross-Site & Multi-Loaf Generalization):** UNKNOWN: requires multi-bakery collection with explicit site_id and physical loaf_id tracking.
- **Protocol I (Multi-Touch Voting / Active Exploration / Online Adaptation (Factory 6-Class)):** UNKNOWN: requires uncontaminated multi-touch exploration sequences grouped by verified physical loaf_id.

