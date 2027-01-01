# PaXini-Grip WS-B1 Dataset Reconciliation & Integrity Audit

- **Generated (UTC):** `2026-12-31T09:00:33+00:00`
- **HF Dataset:** `YiChuLau/paxini-paper-bag-tactile-91hz`
- **Pinned Revision SHA:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **Shift Archives:** `151` zips (`1.240 GiB`, `0` newly scanned / `151` cached)
- **Unique Shift Recordings:** `3,707` → **`2,239` GOLD (60.40%)**, `1,450` REVIEW, `18` REJECTED

## Incremental Delta Since Previous Audit

- **Previous Revision:** `f5e872b406ffda029930e7fd7c828658adadd386` → **Current:** `f5e872b406ffda029930e7fd7c828658adadd386`
- **New Shift Zips Scanned:** `+0` (reused `151`)
- **Recordings Delta:** `+0` total | `+0` GOLD | `+0` REVIEW | `+0` REJECTED | `+0` unique GOLD specimens
- **GOLD Class Delta:** `{}`

## 1. Handoff Claims Reconciliation

| Claim | Handoff Value | Audited Value | Delta | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Shift archives | `151` | `151` | `+0` | EXACT MATCH |
| Total unique shift recordings | `3,706` | `3,707` | `+1` | DISCREPANCY (+1 REJECTED) |
| GOLD recordings | `2,239` | `2,239` | `+0` | EXACT MATCH |
| REVIEW recordings | `1,450` | `1,450` | `+0` | EXACT MATCH |
| REJECTED recordings | `17` | `18` | `+1` | DISCREPANCY (17 4F + 1 3F = 18) |
| Gen 5 training episodes vs GOLD | `2,039` | `2,239` GOLD (`2,039` at cutoff) | `+200` | EXPLAINED (chronological cutoff) |
| Unique `physical_specimen_id` (GOLD) | `1,969` | `2,166` (`1,969` at cutoff) | `+197` | EXPLAINED (+197 post-cutoff; NOT unique loaves) |
| GOLD class distribution (6-class) | 400/400, 460/255, 302/422 | 400/400, 460/255, 302/422 | `0` | EXACT MATCH |
| GOLD device distribution | 2163 / 71 / 5 | 2163 / 71 / 5 | `0` | EXACT MATCH |

### Exact Explanation of the `2,239` GOLD vs `2,039` Gen 5 Training Gap (`-200`)

- **Zero data dropped by `train_tacnet_v2.py` eligibility, deduplication, or `corrections.jsonl`:** All `2,239 / 2,239` GOLD episodes pass `upgrade_legacy_record` + `evaluate_training_eligibility_by_task` and have valid `.npz` tensors (`0` active-contact SHA duplicates; all `5` `undo` records in `corrections.jsonl` target already-quarantined `REVIEW` recordings).
- **Exact chronological cutoff:** `models/bakery_tacnet_v2.npz` (Gen 5, committed `2026-12-30 16:47:29 +0800`) was trained on the `119` shift zips packed up to `2026-12-30T07:05:07.558+00:00`, containing **exactly `2,039` GOLD episodes** and **exactly `1,969` unique `physical_specimen_id`s**.
- **Post-training uploads (`+200` GOLD / `+197` unique specimens):** `32` shift zips uploaded afterward (`{'2026-12-30': 13, '2026-12-31': 19}`) from batch `{'B20261229-LAPTOPV2-SOFT-FRESH-R2': 200}` added `{'soft_bun|verified_fresh': 200}` (`{'2026-12-30': 117, '2026-12-31': 83}`).

## 2. Independent Entity & Hardware Coverage (No Conflation)

| Dimension | Verified Independent Count | Metadata Evidence & Critical Caveats |
| :--- | :--- | :--- |
| Device / Laptop IDs (`device_id`) | `3` | `{'glove_win_01': 139, 'glove_win_02': 3446, 'glove_win_03': 122}` (GOLD: `{'glove_win_01': 71, 'glove_win_02': 2163, 'glove_win_03': 5}`). Forensic `batch_events.jsonl` Windows paths show only **2 distinct OS accounts**: `{'glove_win_01': {'hauza': 890}, 'glove_win_02': {'USER': 190094}, 'glove_win_03': {'USER': 598}}` (`glove_win_02` & `glove_win_03` never overlapped on Dec 28). |
| Human Operators | **0 verified (UNTRACKED)** | `operator_id == worker_id == device_id` on `3,707 / 3,707` (`100%`). No human operator identity is recorded. |
| Physical Gloves / Boards | **0 verified (UNTRACKED)** | No hardware serial/board UID stored; `firmware_version` is `{'': 1, 'unknown': 3706}`. |
| Active Finger Configs (`.npz` verified) | `2` counts / `4` finger subsets | Shift zips: **4-finger** (`3,518` total / `2,105` GOLD), **3-finger** (`189` total / `134` GOLD), **2-finger** (`0`). **CRITICAL CONFOUND:** 100% of the `134` GOLD 3-finger episodes (`Index,Middle,Little` — missing `Ring-Tip`) are in ONE class (`white_sandwich_bread|verified_stale`, batch `B20261229-LAPTOPV2-WHITE-STALE-R1`)! |
| Bakeries / Sites | **0 verified (UNTRACKED)** | `site_id` is hardcoded `{'bakery_line_a': 3707}`; `notes` and `verified_by` are empty on 100% of recordings. |
| Physical Loaves | **0 verified (UNTRACKED)** | No `loaf_id` field exists. `physical_specimen_id` (`2,166` unique in GOLD) auto-increments on every accepted pinch at `4.3–8.2 s` median spacing! |
| Production Batches (`batch_id`) | `14` | `4` Dec 28 un-namespaced batches (`T001–T004`, causing `60` cross-device specimen ID collisions) + `10` Dec 29–31 `LAPTOPV2` batches (`T201–T210`). |
| Collection Sessions (`session_id`) | `6` (`144` calibrations) | `{'20261228_glove_win_01': 139, '20261228_glove_win_02': 187, '20261228_glove_win_03': 122, '20261229_glove_win_02': 1412, '20261230_glove_win_02': 1680, '20261231_glove_win_02': 167}` |
| Collection Days | `4` | UTC / WIB (`UTC+7`) / MYT (`UTC+8`) / zip date dirs all agree: `{'2026-12-28': 448, '2026-12-29': 1412, '2026-12-30': 1680, '2026-12-31': 167}` |

### Sensor Finger-Subset Breakdown (Shift Archives)

| Finger Subset | Active Fingers | All Recordings | GOLD | GOLD Class Distribution |
| :--- | :---: | ---: | ---: | :--- |
| `Index-Tip,Middle-Tip,Ring-Tip,Little-Tip` | `4F` | `3,222` | `2,027` | `{"croissant|verified_fresh": 400, "croissant|verified_stale": 400, "soft_bun|verified_fresh": 445, "soft_bun|verified_stale": 250, "white_sandwich_bread|verified_fresh": 252, "white_sandwich_bread|verified_stale": 280}` |
| `Thumb-Tip,Index-Tip,Middle-Tip,Ring-Tip` | `4F` | `290` | `78` | `{"soft_bun|verified_fresh": 15, "soft_bun|verified_stale": 5, "white_sandwich_bread|verified_fresh": 50, "white_sandwich_bread|verified_stale": 8}` |
| `Index-Tip,Middle-Tip,Little-Tip` | `3F` | `189` | `134` | `{"white_sandwich_bread|verified_stale": 134}` |
| `Thumb-Tip,Middle-Tip,Ring-Tip,Little-Tip` | `4F` | `6` | `0` | `{}` |

## 3. Full Non-GOLD QC Rejection & REVIEW Breakdown (All `1,468` Episodes)

*(All `1,450` `REVIEW` + `18` `REJECTED` = `1,468` non-GOLD recordings; non-exclusive reason counts.)*

| QC Reason Code | Total Non-GOLD | % of Non-GOLD | `REVIEW` | `REJECTED` |
| :--- | ---: | ---: | ---: | ---: |
| `incomplete_release` | `1,195` | `81.40%` | `1,185` | `10` |
| `excessive_movement_artefacts` | `280` | `19.07%` | `276` | `4` |
| `abnormal_sampling_gaps` | `71` | `4.84%` | `70` | `1` |
| `unusable_contact_duration` | `16` | `1.09%` | `0` | `16` |
| `missing_sensor_frames` | `2` | `0.14%` | `0` | `2` |

### Breakdown by Date

| Date | Total | GOLD | GOLD Yield | REVIEW | REJECTED | Top Non-GOLD Reasons |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `2026-12-28` | `448` | `133` | `29.7%` | `311` | `4` | `{"excessive_movement_artefacts": 211, "incomplete_release": 147, "abnormal_sampling_gaps": 26, "unusable_contact_duration": 4}` |
| `2026-12-29` | `1,412` | `912` | `64.6%` | `496` | `4` | `{"incomplete_release": 412, "excessive_movement_artefacts": 60, "abnormal_sampling_gaps": 35, "missing_sensor_frames": 2, "unusable_contact_duration": 2}` |
| `2026-12-30` | `1,680` | `1,111` | `66.1%` | `562` | `7` | `{"incomplete_release": 554, "excessive_movement_artefacts": 9, "abnormal_sampling_gaps": 8, "unusable_contact_duration": 7}` |
| `2026-12-31` | `167` | `83` | `49.7%` | `81` | `3` | `{"incomplete_release": 82, "unusable_contact_duration": 3, "abnormal_sampling_gaps": 2}` |

### Breakdown by Device

| Device | Total | GOLD | GOLD Yield | REVIEW | REJECTED | Top Non-GOLD Reasons |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `glove_win_01` | `139` | `71` | `51.1%` | `67` | `1` | `{"incomplete_release": 54, "excessive_movement_artefacts": 13, "abnormal_sampling_gaps": 11, "unusable_contact_duration": 1}` |
| `glove_win_02` | `3,446` | `2,163` | `62.8%` | `1,268` | `15` | `{"incomplete_release": 1104, "excessive_movement_artefacts": 161, "abnormal_sampling_gaps": 49, "unusable_contact_duration": 13, "missing_sensor_frames": 2}` |
| `glove_win_03` | `122` | `5` | `4.1%` | `115` | `2` | `{"excessive_movement_artefacts": 106, "incomplete_release": 37, "abnormal_sampling_gaps": 11, "unusable_contact_duration": 2}` |

### Breakdown by Bread SKU & Freshness

| Bread Class | Total | GOLD | GOLD Yield | REVIEW | REJECTED | Top Non-GOLD Reasons |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `croissant|verified_fresh` | `500` | `400` | `80.0%` | `100` | `0` | `{"incomplete_release": 93, "excessive_movement_artefacts": 7}` |
| `croissant|verified_stale` | `513` | `400` | `78.0%` | `113` | `0` | `{"incomplete_release": 105, "excessive_movement_artefacts": 5, "abnormal_sampling_gaps": 3}` |
| `soft_bun|verified_fresh` | `1,064` | `460` | `43.2%` | `591` | `13` | `{"incomplete_release": 436, "excessive_movement_artefacts": 207, "abnormal_sampling_gaps": 22, "unusable_contact_duration": 13}` |
| `soft_bun|verified_stale` | `511` | `255` | `49.9%` | `254` | `2` | `{"incomplete_release": 230, "abnormal_sampling_gaps": 20, "excessive_movement_artefacts": 14, "unusable_contact_duration": 2}` |
| `white_sandwich_bread|verified_fresh` | `466` | `302` | `64.8%` | `164` | `0` | `{"incomplete_release": 149, "abnormal_sampling_gaps": 18, "excessive_movement_artefacts": 5}` |
| `white_sandwich_bread|verified_stale` | `653` | `422` | `64.6%` | `228` | `3` | `{"incomplete_release": 182, "excessive_movement_artefacts": 42, "abnormal_sampling_gaps": 8, "missing_sensor_frames": 2, "unusable_contact_duration": 1}` |

## 4. Legacy Baseline Assets (`paper_bag_joint_391.zip` & `data/*.jsonl`)

- **`paper_bag_joint_391.zip`:** `391` GOLD episodes (`{'test': 105, 'train': 286}`), `94` unique `sample_id`s, **`0`** SHA-256 overlap with shift zips.
- **Sensor configs in 391 zip:** `{2: 145, 4: 246}` (`246` 4F + `145` 2F — the ONLY 2-finger recordings in the HF repo).
- **Classes:** `{"fake_foam": 75, "flaky_croissant": 101, "fresh_soft_bun": 89, "pretzel": 45, "raw_dough": 51, "stale_baguette": 15, "water_bottle": 15}`
- **`data/train.jsonl` + `data/test.jsonl`:** `391` total rows (`exact_episode_id_match_with_391_zip=True`).

## 5. Lightsail Fixed Sync Reconciliation vs Shift Audit & Gen 5 Training Pool

| Metric | Lightsail Fixed Sync (`shifts` + `391.zip`) | Shift Archives Only (`shifts/`) | Legacy Baseline (`paper_bag_joint_391.zip`) | Gen 5 Training Pool (Pre-Cutoff) | Exact Reconciliation Formula |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Archives (`.zip`) | **`152`** | `151` | `1` | `119` | `151 shift + 1 legacy = 152` |
| Cumulative raw episode manifest rows | **`68,523`** | `68,132` | `391` | `—` | `68,132 shift manifest rows + 391 legacy = 68,523` (`68,516` raw `_meta.json` entries; `+7` cumulative manifest delta) |
| Deduplicated GOLD episodes | **`2,630`** | `2,239` | `391` | `2039` | `2,239` shift GOLD + `391` legacy (`0` SHA overlap) = `2,630`; minus `391` legacy 7-class and `200` post-cutoff shift GOLD = `2039` Gen 5 |
| Combined specimens | **`2,260`** | `2,166` | `94` | `1969` | `2,166` shift GOLD `physical_specimen_id` + `94` legacy `sample_id` = `2,260`; minus `94` legacy and `197` post-cutoff new specimens = `1969` Gen 5 |

