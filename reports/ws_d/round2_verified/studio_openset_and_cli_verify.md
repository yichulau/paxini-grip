# WS-D Round 2 Studio Open-Set Evaluation & CLI Load Verification

- **Generated UTC:** `2026-12-31T10:18:01.276219+00:00`
- **Host:** `macOS-15.6-arm64-arm-64bit` (`Python 3.12.16`)
- **Base Branch / Commit:** `origin/ws-d/colab-gpu-runner` (`c7757d69377c2c13584b29666b63a96da607a7d6`)
- **Safety Guards Honored:** Zero access to `/Users/yclau/Desktop/paxini-grip-demo`, zero access to `untouched_final_holdout` (440 episodes), $0 spend.

---

## 1. Hard-Surface Real Open-Set Evaluation (`challenge_eval_20261231_163835.jsonl`)

### 1.1 File Integrity & Exact JSONL Schema Audit
- **Path:** `/Users/yclau/.cache/paxini-negatives/challenge_eval_20261231_163835.jsonl`
- **SHA-256:** `b82b8bfcbf270c9c7b890bb6271874f7554cf62f326ec129ade57d0b6fa41aa0` (**prefix `b82b8bfc` VERIFIED**)
- **Touches:** `24` (2F hardware: `Index-Tip, Middle-Tip`, recorded `2026-12-31T08:38:43.694+00:00` -> `2026-12-31T08:40:18.211+00:00`)
- **Top-level JSONL keys (19):** `confidence_pct, decision, gap_pp, is_ood, is_uncertain, ood_distance, ood_threshold, per_finger_max_area_mm2, per_finger_peak_fz_n, physics_summary, probabilities_pct, qa_status, runner_up, sensor_faults, session_s, source, top_candidate, utc, votes`
- **`physics_summary` keys (18):** `active_fingers, compliance_mm2_per_n, crackle_drops, crackle_fft_power, duration_s, finger_area_cv, finger_onset_lag_s, finger_shear_cv, fresh_prob_pct, hysteresis_pct, peak_fxy_n, peak_fz_n, peak_kpa_per_n, relax_pct, shear_ratio_mu, springback_pct, stale_prob_pct, taxel_cv`
- **`probabilities_pct` keys (6):** `croissant|verified_fresh, croissant|verified_stale, soft_bun|verified_fresh, soft_bun|verified_stale, white_sandwich_bread|verified_fresh, white_sandwich_bread|verified_stale`
- **Raw waveforms / tensors present?** **NO.** The JSONL is a post-inference telemetry log written by `_append_challenge_telemetry_jsonl()` during a live Frozen Gen 5 (`ood_threshold=21.334`) run. It does **NOT** store raw 91 Hz `tactile_taxels (T, F, 85, 3)`, `resultant_wrench (T, F, 3)`, `timestamps_s (T,)`, `x_seq (6, 64)`, `x_spatial (10, 85)`, or full 40-dim `x_phys`. No companion raw `.npz` files exist under `/Users/yclau/.cache/paxini-negatives/`.
- **Shortcut-defended preprocessing on JSONL:** **NOT APPLICABLE** (no resting/raw frames are logged in the JSONL). Its exact impact is measured in Section 1.3 on raw vs. shortcut-defended Studio empty-pinch probes.

### 1.2 Hard-Surface Real Open-Set Results (`n=24`)

| Model | Status | Touches | OOD Alone | `OOD or conf<0.80` | Challenge Gate (`OOD or c<0.50 or m<0.10`) | Mean / Max Conf | Mean OOD vs Thr |
|---|---|---:|---:|---:|---:|---|---|
| **Frozen Gen 5** (`bakery_tacnet_v2.npz`) | Logged live telemetry | 24 | 1/24 (4.2%) | 14/24 (58.3%) | 7/24 (29.2%) | 0.6652 / 0.9449 | 13.383 vs 21.334 |
| **A_prime** | **BLOCKED** (missing raw waveforms in JSONL) | 0 / 24 | N/A | N/A | N/A | N/A | thr=10.8508 |
| **B_prime_scratch** | **BLOCKED** (missing raw waveforms in JSONL) | 0 / 24 | N/A | N/A | N/A | N/A | thr=8.8779 |
| **B_prime_finetune** | **BLOCKED** (missing raw waveforms in JSONL) | 0 / 24 | N/A | N/A | N/A | N/A | thr=7.8594 |
| **E_prime_scratch** | **BLOCKED** (missing raw waveforms in JSONL) | 0 / 24 | N/A | N/A | N/A | N/A | thr=23.4995 |
| **E_prime_finetune** | **BLOCKED** (missing raw waveforms in JSONL) | 0 / 24 | N/A | N/A | N/A | N/A | thr=10.5222 |

> **Key Gen 5 Real Hard-Surface Finding:** Only **1/24 (4.2%)** hard-surface touches tripped Gen 5's Mahalanobis OOD threshold (`23.369 > 21.334`), and only **7/24 (29.2%)** were rejected by the challenge certainty gate (`OOD or conf < 0.50 or margin < 0.10`). **17/24 (70.8%)** passed as confident bread decisions: `{'white_sandwich_bread|verified_stale': 14, 'white_sandwich_bread|verified_fresh': 2, 'unknown': 1, 'uncertain': 6, 'soft_bun|verified_fresh': 1}` (max confidence **94.49%** on `soft_bun|verified_fresh`).
> **Unblocking Real Hard-Surface Eval for Round 2 Models:** Evaluating the 5 newly trained Round 2 `.npz` models on real hard surfaces requires raw 91 Hz `.npz` episodes (`tactile_taxels`, `resultant_wrench`, `timestamps_s`) captured on the 2F glove (e.g., via `paxini-grip collect --label hard_surface` or raw episode recording during `--frozen-eval`).

### 1.3 Studio Cross-Check: Synthetic Empty-Pinch Open-Set Evaluation (`n=20`, Defended vs. Raw)

#### A. Shortcut-Defended Probes (`apply_shortcut_defences`, matches Colab L4 Round 2)
| Model | OOD Thr | Touches | OOD Alone | `OOD or conf<0.80` | Challenge Gate (`OOD or c<0.50 or m<0.10`) | Mean / Max Conf | Mean / Max OOD | Colab L4 Exact Match |
|---|---:|---:|---:|---:|---:|---|---|---|
| **Frozen_Gen5** | 21.3335 | 20 | 6/20 (30%) | 8/20 (40%) | 6/20 (30%) | 0.8500 / 0.9943 | 18.5454 / 24.8967 | **YES** |
| **A_prime** | 10.8508 | 20 | 1/20 (5%) | 7/20 (35%) | 1/20 (5%) | 0.8221 / 0.9505 | 8.1302 / 12.2437 | **YES** |
| **B_prime_scratch** | 8.8779 | 20 | 16/20 (80%) | 18/20 (90%) | 18/20 (90%) | 0.8915 / 0.9723 | 10.5203 / 15.0239 | **YES** |
| **B_prime_finetune** | 7.8594 | 20 | 18/20 (90%) | 18/20 (90%) | 18/20 (90%) | 0.9347 / 0.9996 | 10.1632 / 12.8547 | **YES** |
| **E_prime_scratch** | 23.4995 | 20 | 0/20 (0%) | 2/20 (10%) | 2/20 (10%) | 0.8655 / 0.9522 | 12.6316 / 20.4253 | **YES** |
| **E_prime_finetune** | 10.5222 | 20 | 6/20 (30%) | 7/20 (35%) | 6/20 (30%) | 0.9486 / 0.9998 | 9.9268 / 14.8552 | **YES** |

#### B. Raw (Undefended) Probes (`defended=False`, preprocessing ablation on Studio)
| Model | OOD Thr | Touches | OOD Alone | `OOD or conf<0.80` | Challenge Gate (`OOD or c<0.50 or m<0.10`) | Mean / Max Conf | Mean / Max OOD |
|---|---:|---:|---:|---:|---:|---|---|
| **Frozen_Gen5** | 21.3335 | 20 | 1/20 (5%) | 5/20 (25%) | 1/20 (5%) | 0.8533 / 0.9536 | 16.0487 / 21.4060 |
| **A_prime** | 10.8508 | 20 | 19/20 (95%) | 20/20 (100%) | 19/20 (95%) | 0.6456 / 0.8678 | 14.6957 / 17.7126 |
| **B_prime_scratch** | 8.8779 | 20 | 18/20 (90%) | 18/20 (90%) | 18/20 (90%) | 0.8816 / 0.9423 | 11.5969 / 18.1210 |
| **B_prime_finetune** | 7.8594 | 20 | 14/20 (70%) | 14/20 (70%) | 14/20 (70%) | 0.9868 / 0.9970 | 8.3148 / 12.3200 |
| **E_prime_scratch** | 23.4995 | 20 | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) | 0.9034 / 0.9467 | 12.9356 / 17.9615 |
| **E_prime_finetune** | 10.5222 | 20 | 2/20 (10%) | 4/20 (20%) | 2/20 (10%) | 0.9266 / 0.9858 | 8.2648 / 13.7199 |

---

## 2. CLI Load, Banner & Embedded Hash Verification (All 5 Round 2 `.npz` Models)

### Code Gaps Found & Fixed (Minimal Non-Breaking Support)
- On base commit `c7757d69`, `paxini_grip/tacnet_v2.py` lacked `TacNetV2.backbone_fingerprint()` (causing `OnlineRecursiveAdapter` telemetry/state checks to fail with `AttributeError`) and did not load embedded `model_banner` / `model_sha256` keys from `.npz`.
- `paxini_grip/cli.py` and `paxini_grip/challenge_runner.py` lacked `--frozen-eval` isolation and did not print `model_banner`, `model_sha256` verification, or `backbone_fingerprint()` on startup.
- Added minimal non-breaking support in `paxini_grip/tacnet_v2.py`, `paxini_grip/cli.py`, `paxini_grip/challenge_runner.py`, plus unit tests in `tests/test_tacnet_v2.py`.
- **Fingerprint Note:** Runtime `TacNetV2.backbone_fingerprint()` implements WS-A's canonical length-prefixed `<f4` format (`\x00{k}:{shape}:{len}:`). The Round 2 Colab export script wrote an unseparated `str(arr.shape)` variant into sidecar `_meta.json`; both hashes are preserved in `studio_openset_and_cli_verify.json` for auditability.

### Verification Summary Table
| Candidate | `.npz` Banner | Embedded `model_sha256` (Verified) | WS-A `backbone_fingerprint()` | CLI `--frozen-eval` Load |
|---|---|---|---|---|
| **A_prime** | Present & Printed | `6f7a43fc83e2ca84...` (**VERIFIED**) | `857a952bef4a2c9f...` | **PASS** (0 tracebacks; stops cleanly at USB serial check) |
| **B_prime_scratch** | Present & Printed | `20f4b28f96a3b940...` (**VERIFIED**) | `c5c5ca8de050dcff...` | **PASS** (0 tracebacks; stops cleanly at USB serial check) |
| **B_prime_finetune** | Present & Printed | `71f620f3ad751b31...` (**VERIFIED**) | `e397a9e65c6ffec4...` | **PASS** (0 tracebacks; stops cleanly at USB serial check) |
| **E_prime_scratch** | Present & Printed | `d1d706bb9e4ee58a...` (**VERIFIED**) | `ee508fe225ab57c8...` | **PASS** (0 tracebacks; stops cleanly at USB serial check) |
| **E_prime_finetune** | Present & Printed | `5e5d03adeb7a0a7b...` (**VERIFIED**) | `54239ac7e7cb46e1...` | **PASS** (0 tracebacks; stops cleanly at USB serial check) |

### Exact CLI Stdout / Stderr Excerpts (Mac Studio)

#### `A_prime`
Command: `.venv/bin/python -m paxini_grip.cli challenge --model models/candidates/ws_d_round2/tacnet_v2_A_prime_f5e872b4.npz --frozen-eval` (exit code `1` — no physical USB glove connected on Studio)
```text
Loaded TacNetV2 Gen 6 from models/candidates/ws_d_round2/tacnet_v2_A_prime_f5e872b4.npz (6 classes)
Model banner         : PAXINI TacNetV2 | candidate=A_prime | protocol=WS-B_VERIFIED_6CLASS_CONSERVATIVE | rev=f5e872b4 | split_sha256=2570726190c5 | shortcut_defences=True | indep_val_4F=0.1600 | indep_val_sim2F_IM=0.1600 | model_sha256=6f7a43fc83e2ca84
Model SHA-256        : 6f7a43fc83e2ca845df408e2cf0ff57cc1193cdfa0265547cdc69fca009dc529 [VERIFIED]
Backbone fingerprint : 857a952bef4a2c9f6f41b0b86c5bb28dbe73d8271e2b1a937de98839486c4054
Online adaptation    : DISABLED (isolated frozen eval — online state untouched)
[stderr] No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).
Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry.
```

#### `B_prime_scratch`
Command: `.venv/bin/python -m paxini_grip.cli challenge --model models/candidates/ws_d_round2/tacnet_v2_best_scratch_B_prime_scratch_f5e872b4.npz --frozen-eval` (exit code `1` — no physical USB glove connected on Studio)
```text
Loaded TacNetV2 Gen 6 from models/candidates/ws_d_round2/tacnet_v2_best_scratch_B_prime_scratch_f5e872b4.npz (6 classes)
Model banner         : PAXINI TacNetV2 | candidate=B_prime_scratch | protocol=WS-B_VERIFIED_6CLASS_CONSERVATIVE | rev=f5e872b4 | split_sha256=2570726190c5 | shortcut_defences=True | indep_val_4F=0.1853 | indep_val_sim2F_IM=0.1747 | model_sha256=20f4b28f96a3b940
Model SHA-256        : 20f4b28f96a3b9407f2efbe010b3e33bbbf3c4214bba78cc7f24347a6b919351 [VERIFIED]
Backbone fingerprint : c5c5ca8de050dcffa3e22f89852ed8fd55a181e8cf98de9af3016a646238b518
Online adaptation    : DISABLED (isolated frozen eval — online state untouched)
[stderr] No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).
Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry.
```

#### `B_prime_finetune`
Command: `.venv/bin/python -m paxini_grip.cli challenge --model models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz --frozen-eval` (exit code `1` — no physical USB glove connected on Studio)
```text
Loaded TacNetV2 Gen 6 from models/candidates/ws_d_round2/tacnet_v2_best_finetune_B_prime_finetune_f5e872b4.npz (6 classes)
Model banner         : PAXINI TacNetV2 | candidate=B_prime_finetune | protocol=WS-B_VERIFIED_6CLASS_CONSERVATIVE | rev=f5e872b4 | split_sha256=2570726190c5 | shortcut_defences=True | indep_val_4F=0.6400 | indep_val_sim2F_IM=0.5347 | model_sha256=71f620f3ad751b31
Model SHA-256        : 71f620f3ad751b317cac7e5993af4e4acf6f7d5d3fd41e29d21a5e3ac324ac2c [VERIFIED]
Backbone fingerprint : e397a9e65c6ffec40db2932b5b550436dc3118fe9fd09e0b32f728080cea6332
Online adaptation    : DISABLED (isolated frozen eval — online state untouched)
[stderr] No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).
Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry.
```

#### `E_prime_scratch`
Command: `.venv/bin/python -m paxini_grip.cli challenge --model models/candidates/ws_d_round2/tacnet_v2_E_prime_scratch_f5e872b4.npz --frozen-eval` (exit code `1` — no physical USB glove connected on Studio)
```text
Loaded TacNetV2 Gen 6 from models/candidates/ws_d_round2/tacnet_v2_E_prime_scratch_f5e872b4.npz (6 classes)
Model banner         : PAXINI TacNetV2 | candidate=E_prime_scratch | protocol=WS-B_VERIFIED_6CLASS_CONSERVATIVE | rev=f5e872b4 | split_sha256=2570726190c5 | shortcut_defences=True | indep_val_4F=0.1579 | indep_val_sim2F_IM=0.1579 | model_sha256=d1d706bb9e4ee58a
Model SHA-256        : d1d706bb9e4ee58a695befb53b58e2aa8f7567330bfd5b08e6522bd9f88c1a3e [VERIFIED]
Backbone fingerprint : ee508fe225ab57c8235073680614ef33dd6512688d7bd3e137eeb08c9b867b61
Online adaptation    : DISABLED (isolated frozen eval — online state untouched)
[stderr] No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).
Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry.
```

#### `E_prime_finetune`
Command: `.venv/bin/python -m paxini_grip.cli challenge --model models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz --frozen-eval` (exit code `1` — no physical USB glove connected on Studio)
```text
Loaded TacNetV2 Gen 6 from models/candidates/ws_d_round2/tacnet_v2_E_prime_finetune_f5e872b4.npz (6 classes)
Model banner         : PAXINI TacNetV2 | candidate=E_prime_finetune | protocol=WS-B_VERIFIED_6CLASS_CONSERVATIVE | rev=f5e872b4 | split_sha256=2570726190c5 | shortcut_defences=True | indep_val_4F=0.6000 | indep_val_sim2F_IM=0.4884 | model_sha256=5e5d03adeb7a0a7b
Model SHA-256        : 5e5d03adeb7a0a7b382df5acbfb9f99839868e7e3e18e84d8480767418554971 [VERIFIED]
Backbone fingerprint : 54239ac7e7cb46e12470b41cac00daec6cf63584a39f78047c5f40aa8c3bc09a
Online adaptation    : DISABLED (isolated frozen eval — online state untouched)
[stderr] No Paxini USB serial ports found (COM*, /dev/cu.usbmodem*, /dev/cu.usbserial*, /dev/ttyACM*).
Plug in 1 board (2 fingertips) or 2 boards (4 fingertips) and retry.
```

