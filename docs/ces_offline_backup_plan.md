# CES Offline Backup Demonstration Package Plan & Manifest Specification

**Workstream:** WS-E (PAXINI-CES-ML-001)  
**Target Platform:** YC's MacBook Pro (Apple Silicon `aarch64-apple-darwin`, macOS, zero Wi-Fi/internet, zero webcam, 100% Rerun)  
**Supported Gloves (derived dynamically from board specs or fixture metadata):** 4-finger IMRL (`Index-Tip, Middle-Tip, Ring-Tip, Little-Tip`, 4×85 = 340 taxels), 4-finger TIMR (`Thumb-Tip, Index-Tip, Middle-Tip, Ring-Tip`, 4×85 = 340 taxels), and YC's 2-finger IM glove (`Index-Tip, Middle-Tip`, 2×85 = 170 taxels)

---

## 1. Purpose & Non-Negotiable Offline Guarantees

CES exhibition halls routinely suffer saturated Wi-Fi, captive portals, and zero outbound connectivity. The offline backup package guarantees that YC's MacBook Pro (and a spare macOS arm64 laptop if needed) can run a complete, judge-ready demonstration with **zero internet access, zero cloud sync, zero webcam input, and zero silent model substitutions**:

1. **Explicit Verified Model Pinning:** Every launch verifies the selected model's SHA-256 digest and runs deterministic 4F + 2F pure-NumPy inference self-tests before opening Rerun.
2. **Zero Silent Fallback to Legacy/Bootstrap:** Missing or corrupted primary weights **never** silently downgrade to `models/paper_bag_tacnet.npz` (Gen 3) or Gen 0 bootstrap weights. Fallback to the cold Gen 5 copy is an explicit, auditable operator action.
3. **Unmistakable `REPLAY` Provenance:** Every recorded example session is tagged `is_replay=True`, `source_provenance="recorded_replay"`, and renders a prominent **`REPLAY — RECORDED TACTILE FIXTURE (NOT LIVE GLOVE)`** banner plus active glove configuration (`2 fingers` vs `4 fingers`) in Rerun.
4. **No Synthetic Fixtures in the Production CES USB:** Synthetic fixtures are strictly confined to automated unit tests (`SYNTHETIC TEST FIXTURE`) and are excluded from the booth backup USB. Real recorded 4F (IMRL + TIMR) fixtures already live in `tests/fixtures/recorded_tactile/` (training-shift recordings from `2026-12-28` / `2026-12-29`; not held-out evaluations). Real 2-finger hardware recordings do not exist yet — any 2-finger replay sliced from a 4-finger recording via `--derive-2f` is permanently labelled `DERIVED` (`Not real 2-finger hardware`) until real 2F recordings are captured.

---

## 2. Frozen Offline Backup Package Layout

Store the complete immutable package on **both** the MacBook Pro local SSD (`~/Desktop/PAXINI_CES_OFFLINE_BACKUP/`) **and** two identical USB-C flash drives (Primary + Spare):

```text
PAXINI_CES_OFFLINE_BACKUP/
├── ces_offline_backup_manifest.json          # Machine-verifiable SHA-256 manifest (Section 3)
├── QUICK_TROUBLESHOOTING.md                  # 1-page booth-side cheat sheet (Section 5)
├── app/
│   └── paxini-grip/                          # Clean git archive at frozen release tag/commit
│       ├── paxini_grip/
│       ├── scripts/launch_ces_showcase.sh    # One-click macOS showcase launcher
│       ├── scripts/verify_repo.py            # Offline repo policy + pytest gate
│       └── scripts/bench_check.py            # Hardware noise/weight/bread bench diagnostic
├── models/
│   ├── selected/
│   │   ├── bakery_tacnet_v2.npz              # Frozen selected model (Gen 5 multi-view 4F+2F SWA)
│   │   └── bakery_tacnet_v2_meta.json        # Matching verified metadata JSON
│   └── fallback_gen5/
│       ├── bakery_tacnet_v2.npz              # Identical cold-backup Gen 5 checkpoint (checksum-verified)
│       └── bakery_tacnet_v2_meta.json        # Identical cold-backup metadata JSON
├── env/
│   ├── requirements-frozen-macos-arm64.txt   # Exact `pip freeze` lockfile from verified `.venv`
│   ├── python_rerun_versions.txt             # Exact Python + rerun-cli version record
│   └── wheelhouse/                           # Pre-downloaded macOS arm64 `.whl` cache for offline venv rebuild
├── launchers/
│   ├── CES_Showcase_Blind.command            # Double-click macOS launcher (`--mode blind --spawn`)
│   ├── CES_Showcase_Inspect_Croissant.command # Mode B launcher (`--mode inspect --product croissant --spawn`; Mode B requires --product)
│   ├── CES_Showcase_Explore.command          # Double-click macOS launcher (`--mode explore --spawn`)
│   ├── CES_Replay_4F_Demo.command            # Double-click offline REPLAY (`--replay tests/fixtures/recorded_tactile --spawn`)
│   ├── CES_Replay_2F_Derived_Demo.command    # Double-click offline DERIVED 2F REPLAY (`--replay tests/fixtures/recorded_tactile --derive-2f --spawn`; until real 2F fixtures exist)
│   └── CES_Hardware_Check.command            # Double-click diagnostic (`--check-only`)
└── replay_fixtures/                          # Target USB bundle (seeded from tests/fixtures/recorded_tactile/)
    ├── recorded_tactile/                     # Shipped real 4F fixtures (2x IMRL croissant + 2x TIMR soft_bun/white_bread)
    │   ├── manifest.json                     # Verified SHA-256 + per-episode IMRL/TIMR finger_names
    │   └── *.npz                             # croissant_fresh_4f, croissant_stale_4f, soft_bun_fresh_4f, white_bread_stale_4f
    └── 2finger_yc_glove/                     # PENDING: real 2F hardware fixtures do not exist yet (use --derive-2f only as DERIVED)
```

---

## 3. Machine-Readable Manifest Specification (`ces_offline_backup_manifest.json`)

Every artifact in the backup package is pinned by path, byte size, and full 64-character SHA-256 digest:

```json
{
  "schema": "paxini_ces_offline_backup_manifest_v1",
  "event": "CES",
  "workstream": "PAXINI-CES-ML-001",
  "created_at_utc": "2026-12-31T08:00:00Z",
  "target_platform": {
    "os": "macOS",
    "arch": "arm64",
    "python_version": "3.14.5",
    "rerun_cli_version": "0.47.0",
    "offline_only": true,
    "webcam_required": false
  },
  "app_version": {
    "package_name": "paxini-grip",
    "package_version": "0.1.0",
    "git_commit_sha": "<FILL_AT_FREEZE_AFTER_WSA_WSE_MERGE>",
    "git_tag": "ces-2027-showcase-rc1",
    "verify_repo_passed": true
  },
  "selected_model": {
    "role": "primary_showcase_model",
    "path": "models/selected/bakery_tacnet_v2.npz",
    "meta_path": "models/selected/bakery_tacnet_v2_meta.json",
    "architecture": "tacnet_v2_spatial",
    "model_generation": 5,
    "supported_finger_counts": [2, 4],
    "bytes": 888676,
    "sha256": "01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7",
    "sha256_short": "01bee60782b9"
  },
  "fallback_gen5_model": {
    "role": "frozen_gen5_cold_fallback",
    "path": "models/fallback_gen5/bakery_tacnet_v2.npz",
    "meta_path": "models/fallback_gen5/bakery_tacnet_v2_meta.json",
    "architecture": "tacnet_v2_spatial",
    "model_generation": 5,
    "supported_finger_counts": [2, 4],
    "bytes": 888676,
    "sha256": "01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7",
    "sha256_short": "01bee60782b9",
    "silent_fallback_allowed": false
  },
  "dependencies": {
    "lockfile": "env/requirements-frozen-macos-arm64.txt",
    "wheelhouse_dir": "env/wheelhouse",
    "critical_packages": [
      "numpy",
      "scipy",
      "rerun-sdk",
      "paxini-sdk",
      "pyserial",
      "Pillow"
    ]
  },
  "launch_scripts": [
    "app/paxini-grip/scripts/launch_ces_showcase.sh",
    "launchers/CES_Showcase_Blind.command",
    "launchers/CES_Showcase_Inspect_Croissant.command",
    "launchers/CES_Showcase_Explore.command",
    "launchers/CES_Replay_4F_Demo.command",
    "launchers/CES_Replay_2F_Derived_Demo.command",
    "launchers/CES_Hardware_Check.command"
  ],
  "replay_sessions": [
    {
      "bundle_id": "ces_replay_4f_real",
      "path": "tests/fixtures/recorded_tactile",
      "finger_configuration": "4F IMRL (Index, Middle, Ring, Little) + 4F TIMR (Thumb, Index, Middle, Ring) · 85 taxels each",
      "is_replay": true,
      "source_provenance": "recorded_replay",
      "is_synthetic": false,
      "is_training_shift": true,
      "source_dataset": "YiChuLau/paxini-paper-bag-tactile-91hz@f5e872b4 (2026-12-28..29 training-shift recordings; not held-out)"
    },
    {
      "bundle_id": "ces_replay_2f_pending_real_hardware",
      "path": "tests/fixtures/recorded_tactile (--derive-2f)",
      "finger_configuration": "DERIVED 2-finger view (Index-Tip, Middle-Tip) from 4F recordings — NOT real 2F hardware",
      "is_replay": true,
      "is_derived": true,
      "source_provenance": "recorded_replay",
      "is_synthetic": false,
      "note": "Real 2-finger hardware fixtures do not exist yet; replace with genuine 2F recordings once captured."
    }
  ],
  "hardware_diagnostics": [
    "scripts/launch_ces_showcase.sh --check-only --expected-sha256 01bee60782b9",
    ".venv/bin/paxini-grip list",
    ".venv/bin/paxini-grip smoke --port <AUTO_DETECTED_PORT> --calibrate --duration 5",
    ".venv/bin/python scripts/bench_check.py --calibrate"
  ]
}
```

---

## 4. Freeze & Packaging Procedure (Run Before Departing for CES)

1. **Merge & verify release commit** (after WS-A + WS-E merge):
   ```bash
   .venv/bin/python scripts/verify_repo.py
   git rev-parse HEAD
   ```
2. **Pin dependencies & build offline wheelhouse** (while still online):
   ```bash
   .venv/bin/pip freeze > env/requirements-frozen-macos-arm64.txt
   .venv/bin/pip download -r env/requirements-frozen-macos-arm64.txt -d env/wheelhouse
   .venv/bin/python --version > env/python_rerun_versions.txt
   .venv/bin/rerun --version >> env/python_rerun_versions.txt
   ```
3. **Copy & verify primary + cold-fallback Gen 5 models:**
   ```bash
   shasum -a 256 models/bakery_tacnet_v2.npz
   # Must match: 01bee60782b910157c72c6b8d0809f7f90a32afadc36d2b5132051939f44cdc7
   ```
4. **Verify shipped real recorded `REPLAY` fixtures** (`tests/fixtures/recorded_tactile/`, 4F IMRL + TIMR; plus clearly-labelled `--derive-2f` DERIVED view until genuine 2F hardware fixtures are captured):
   ```bash
   scripts/launch_ces_showcase.sh --check-only --replay tests/fixtures/recorded_tactile --expected-sha256 01bee60782b9
   scripts/launch_ces_showcase.sh --check-only --replay tests/fixtures/recorded_tactile --derive-2f --expected-sha256 01bee60782b9
   ```
5. **Airplane-mode dress rehearsal:** Turn off Wi-Fi on YC's MacBook Pro and verify:
   - Live launch on the active glove (2F or 4F) passes `--check-only` and displays the exact active finger banner.
   - Offline REPLAY launch works in `< 5 s` and renders the bold **`REPLAY`** badge and adaptive 2-dome / 4-dome Rerun layout.

---

## 5. Quick Booth-Side Troubleshooting Instructions (Offline Cheat Sheet)

| Symptom on Booth Floor | Fast Fix (Target < 30 Seconds) |
| :--- | :--- |
| **`GLOVE NOT DETECTED`** | 1. Confirm you are using a **verified USB-C data cable** (NEVER a 5A e-marked PD charging-only cable such as Hynetek `0x2E99`).<br>2. Unplug and replug USB for **2 seconds** to reset the GEN4 MCU.<br>3. Run `scripts/launch_ces_showcase.sh --check-only` to confirm `/dev/cu.usbmodem*`. |
| **Timeout / `buffered 0 bytes` / `code 0x17`** | Unplug USB cable for **2 seconds**, reseat any loose fingertip FPC ribbon connector, plug back in, and relaunch. |
| **Unexpected finger count (`1F` or `3F`)** | Check the active finger banner in terminal/Rerun to see which fingertip is missing; reseat that fingertip's FPC cable and replug USB. If unrecoverable on stage, switch to YC's 2-finger glove (`Index-Tip, Middle-Tip`) or `--replay`. |
| **Rerun window closed accidentally** | Re-run `scripts/launch_ces_showcase.sh --mode blind --spawn`. No reboot required. |
| **Model missing or SHA-256 error** | Copy `models/fallback_gen5/bakery_tacnet_v2.npz` (+ `_meta.json`) from the backup USB into `models/bakery_tacnet_v2.npz`, then run `scripts/launch_ces_showcase.sh --check-only --expected-sha256 01bee60782b9`. |
| **Resting force drifting (`SENSOR BASELINE DRIFT`)** | Hold hand completely open in free air (no bread contact) and re-zero (`calibrate`). |
| **Repeated `UNCERTAIN` verdicts** | Reposition fingers squarely on the bread center, hold steady for 1.5 s, or switch to `--mode explore` (multi-touch consensus). |
| **Hardware unavailable / urgent live fallback** | Launch recorded REPLAY immediately (`< 5 s`):<br>`scripts/launch_ces_showcase.sh --mode blind --replay tests/fixtures/recorded_tactile --spawn`<br>*(or `--mode inspect --product croissant --replay tests/fixtures/recorded_tactile/croissant_fresh_4f.npz --spawn`; add `--derive-2f` only as a clearly-labelled DERIVED 2F view)* — always leave the **`REPLAY`** banner visible to judges. |
| **Rebuild `.venv` offline on spare MacBook** | `python3 -m venv .venv && .venv/bin/pip install --no-index --find-links env/wheelhouse -r env/requirements-frozen-macos-arm64.txt` |
