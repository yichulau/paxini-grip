# Paxini Grip — Administrator Provisioning & Maintenance Guide

This guide is for IT / QA administrators. Factory workers only use the
[Worker Quick Guide](worker_quick_guide.md) and never see tokens, terminals, ports or Python.

Everything below runs on the worker Mac (macOS 12+, Apple Silicon or Intel) with a Paxini GEN4
High-Speed Communication Board (`Paxini__Adapter`, USB `28E9:018A`) and a **verified USB data cable**
(never a 5 A e-marked PD charging-only cable).

---

## 1. Install (one time per Mac)

```bash
git clone <repo> ~/paxini-grip && cd ~/paxini-grip
scripts/install_worker_macos.sh
```

The installer:

1. creates `~/Library/Application Support/PaxiniGrip/` (`config/`, `secrets/` `0700`, `releases/`, `state/`, `logs/`, `cache/`),
2. builds an isolated venv at `…/PaxiniGrip/venv` and installs `paxini-grip[game,vision,factory]`,
3. builds `Paxini Grip.app` into `/Applications` (or `~/Applications`) via `scripts/build_macos_worker_app.py`.

It **never** removes `com.apple.quarantine` or weakens Gatekeeper.

Double-clicking `Paxini Grip.app` runs the launcher, which:

- runs `paxini-grip worker` → the `paxini_grip.worker_lifecycle` startup check (environment, model
  SHA-256 + `TacNet91Hz` integrity with automatic rollback, offline-safe update check, glove discovery), then
- opens the hands-free **Rerun Worker Mode** directly. Output goes to `…/PaxiniGrip/logs/launcher.log`.

Launcher maintenance switches (run the inner executable from a terminal):

```bash
"/Applications/Paxini Grip.app/Contents/MacOS/paxini-grip-launcher" --dry-run     # JSON startup report, no UI, no sync
"/Applications/Paxini Grip.app/Contents/MacOS/paxini-grip-launcher" --status      # JSON startup report (offline)
"/Applications/Paxini Grip.app/Contents/MacOS/paxini-grip-launcher" --rollback    # roll back to previous model release
"/Applications/Paxini Grip.app/Contents/MacOS/paxini-grip-launcher" --admin-diagnostics --lang zh
```

## 2. Provision the workstation (`paxini-grip provision-worker`)

```bash
VENV=~/Library/Application\ Support/PaxiniGrip/venv/bin
export PAXINI_HF_TOKEN_ADMIN='<paste private token here, never commit it>'
"$VENV/paxini-grip" provision-worker \
  --device-id glove_01 \
  --site-id bakery_line_a \
  --language ms \
  --model-repo your-org/paxini-tacnet-private \
  --dataset-repo your-org/paxini-shifts-private \
  --hf-token-env PAXINI_HF_TOKEN_ADMIN \
  --macos-keychain
unset PAXINI_HF_TOKEN_ADMIN
```

| Flag | Notes |
| :--- | :--- |
| `--device-id`, `--site-id` | Stamped on every episode / journal event (`worker_id`). |
| `--language id-ID\|en\|zh\|ms` | Default Worker Mode language (aliases: `id`, `id_ID`, `indonesian`, `zh-CN`, `ms-MY`, `bm`). Workers can switch live with **L** / the **Language** tile; their choice is saved. (`vi/es/fr` are accepted for legacy configs and fall back to English.) |
| `--model-repo`, `--dataset-repo` | Optional private Hugging Face repos. Leave empty for fully offline sites (HUD shows ⚪ *Saved on this computer*). |
| `--hf-token-env` / `--macos-keychain` | Token is stored **only** in the macOS Keychain or `secrets/credentials.json` (`0600` in a `0700` dir). Never in `worker_config.json`, never shown to workers, never logged. Prefer `--hf-token-env` over `--hf-token` so the token is not in shell history. |
| `--worker-mode worker` | Default. `Paxini Grip.app` always opens Worker Mode; the legacy `collect` / `game` flows remain available via `python -m paxini_grip.worker_lifecycle launch`. |
| `--seed-model` | Initial `TacNet91Hz` `.npz` copied into an atomic versioned release. |

Verify with `paxini-grip worker-status --no-sync` (prints the redacted startup report).

### Worker language (Bahasa Indonesia, English, 中文, Bahasa Melayu)

Precedence, highest first: `paxini-grip worker --language id-ID` (alias `--lang`) > the worker's saved choice
(`<worker-home>/config/language_preference.json`, written by the first-launch language screen or the
**Language** tile) > `PAXINI_DEFAULT_LANGUAGE` (environment, or `<worker-home>/pilot_config.env`) >
`provision-worker --language` > English. Everything lives outside `Paxini Grip.app`, so it survives restarts and upgrades.

```bash
paxini-grip set-default-language id-ID                       # Indonesian station default (pilot_config.env)
paxini-grip set-default-language id-ID --reset-worker-choice  # ...and show the language screen again
paxini-grip voice-check --language id                        # offline voice (Damayanti) status
PAXINI_DEFAULT_LANGUAGE=id-ID bash scripts/install_worker_macos.sh   # preconfigure at install time
```

On first launch (no saved choice, no `--language`), Worker Mode opens a big 4-tile language screen with the
admin default preselected and spoken first; one tap (or keys `1`–`4`) saves it, and after 45 s the admin default
is kept automatically. Spoken guidance is 100% offline macOS `say` with an auto-detected voice per language
(Damayanti `id_ID`, Amira `ms_MY`, Tingting `zh_CN`, Samantha `en_US`); without a matching voice the app falls back
to offline system sounds — never another language's voice. Install Damayanti via **System Settings → Accessibility →
Spoken Content → System Voice → Manage Voices → Indonesian**. `--no-voice`, `PAXINI_VOICE=0` mute speech only.
See [`packaging/macos/ADMIN_PROVISIONING.md`](../packaging/macos/ADMIN_PROVISIONING.md) for the standalone-DMG flow.

## 3. Batch tasks: QR / barcode payloads and preassigned schedules

**Product identity and bread quality are separate fields.** `PROD` says *what* the item is
(`white_sandwich_bread`, `brioche_bun`, `baguette`, `banh_mi`, …) and must never contain quality words
(`fresh`, `stale`, `underproofed`, …) — such codes are rejected. `COND` is the **independently verified**
condition and is the only source of `ground_truth_label`:

`verified_fresh` · `verified_stale` · `verified_underproofed` · `verified_overproofed` · `verified_soft` · `verified_firm`

### QR / barcode formats (requires terminal focus)

> **Important (`.app` vs terminal):** A USB HID barcode/QR scanner types into standard input (`stdin`).
> When workers double-click **`Paxini Grip.app`**, `stdin` is detached (no terminal window), so USB HID
> scanning and keyboard shortcuts do **not** reach the process. For zero-terminal `.app` workstations,
> deploy a preassigned `batch_tasks.json` schedule so workers use the clickable **Next task** tile in Rerun.
> To use a USB HID QR/barcode scanner interactively, run `paxini-grip worker` in a focused terminal window
> (or pass `--batch-qr` / `--task-id` at launch).

```text
PROD=white_sandwich_bread|BATCH=B20261225-01|COND=verified_fresh|TARGET=50
PROD=brioche_bun;BATCH=B20261225-02;COND=stale;TARGET=20;BY=QA-LAB-02
{"product": "white_sandwich_bread", "batch_id": "B20261225-01", "condition": "verified_fresh", "target": 50, "verified_by": "QA-LAB-02"}
T-0001                      # preassigned task ID (looked up in the schedule)
TASK=T-0001
```

Accepted keys (case-insensitive): `PROD|PRODUCT|PRODUCT_ID`, `NAME|PRODUCT_NAME`, `BATCH|BATCH_ID|LOT`,
`COND|CONDITION|VERIFIED_CONDITION`, `TARGET|N|COUNT`, `TASK|TASK_ID`, `VERIFIED_BY|VERIFIER|BY|QA`,
`PROV|PROVENANCE` (`independent_batch_verification` default, `supervisor_verification`, `lab_reference_test`,
`preassigned_task_schedule`). Optional `PAXINI:` prefix is stripped. `BATCH` allows letters, digits, `.`, `_`, `-` (max 64).

**Hard invariant:** a code or correction with provenance `model_prediction` (or `pseudo_label`,
`self_training`, any `model*`) is refused with `ValueError`. Model outputs are only ever stored as
`model_prediction_before_update` for evaluation.

### Preassigned task schedule (required for zero-terminal `Paxini Grip.app` use)

Place the day's plan at `~/Library/Application Support/PaxiniGrip/config/batch_tasks.json`
(or pass `paxini-grip worker --task-schedule <file>`). Zero-terminal **`Paxini Grip.app`** operation relies
on this schedule and the clickable **Next task** control tile in Rerun (no keyboard, terminal, or USB HID
scanner required; in terminal mode, key **N** triggers the same action).

```json
{
  "schema": "paxini_batch_task_schedule_v1",
  "site_id": "bakery_line_a",
  "date": "2026-12-25",
  "tasks": [
    {"task_id": "T-0001", "product": "white_sandwich_bread", "batch_id": "B20261225-01",
     "verified_condition": "verified_fresh", "target_specimens": 50, "verified_by": "QA-LAB-02"},
    {"task_id": "T-0002", "product": "brioche_bun", "batch_id": "B20261225-02",
     "verified_condition": "verified_stale", "target_specimens": 20}
  ]
}
```

Re-scanning a known batch resumes it at the next specimen. A tag that disagrees with an already recorded
batch (different product or condition) is refused (*conflicts with the verified batch record*) — fix it with a
supervisor correction, not a new scan.

## 4. Data, durability, corrections & supervisor sign-off

| Path (under `~/Library/Application Support/PaxiniGrip/`) | Content |
| :--- | :--- |
| `state/batch_collection/batch_events.jsonl` | Append-only, `fsync`'d audit journal (batch selections, episodes, undo, corrections, sign-offs). |
| `state/batch_collection/batch_session_state.json` | Atomic snapshot. On restart the snapshot is loaded and newer journal events are replayed — no progress is lost after a crash or power cut. |
| `data/shifts/<YYYYMMDD>_<device>/<fingers>/episodes/ep_NNNN.npz` + `_meta.json` | Raw 91 Hz `(T, F, 85, 3)` taxels + raw wrench, calibrated wrench, `batch_id`, `specimen_id`, `product_identity`, `verified_condition`, `ground_truth_label`, `label_provenance`. |
| `state/hardware_state.json` | Last glove discovery + calibration metadata. |
| `logs/launcher.log` | Launcher and Worker Mode console output. |

Undo (**U**) marks the episode `undone` in the journal, frees the specimen ID, and flags the dataset entry
`ground_truth_status=undone, excluded_from_training=true`; tensors are kept so the action is auditable.

Corrections and sign-offs are scripted (Python, from the worker venv):

```python
from paxini_grip.batch_collection import BatchCollectionSession
s = BatchCollectionSession("~/Library/Application Support/PaxiniGrip/state/batch_collection")
s.correct_specimen("B20261225-01-S0012", corrected_by="SUP-04", reason="rack tag misprint",
                   verified_condition="verified_stale")            # full before/after audit trail
s.supervisor_verify("SUP-04", batch_id="B20261225-01", note="spot check 5/5 OK")
```

## 5. Diagnostic mode

```bash
paxini-grip worker --admin-diagnostics            # adds a "Diagnostics" Rerun tab; key D toggles it
```

The diagnostic tab shows serial ports, firmware, per-finger raw vs baseline Fz, drift maximum, taxel
variance, measured Hz, calibration ID, model version / SHA-256 / source, the batch journal path, recovered
events and the sync log. None of this appears on the worker's primary screen.

Other useful flags: `--lang en|zh|ms`, `--batch-qr '<payload>'`, `--task-id T-0001`,
`--port /dev/cu.usbmodemXXXX` (repeat for 2 boards), `--no-sync` (fully offline), `--no-audio`,
`--no-controls`, `--connect` (attach to an open Rerun viewer).

Audio cues use macOS system sounds via `afplay` (connected = Glass, calibrated = Hero, accepted = Pop,
rejected = Basso, batch complete = Purr, error = Sosumi, undo = Tink, scan = Morse). Set `PAXINI_AUDIO=0`
to mute. Large instructions are also rendered as a banner image with a CJK-capable system font so Chinese
text is legible regardless of the viewer's font support.

## 6. Model version rollback

```bash
paxini-grip worker-rollback                         # back to the previous known-good release
paxini-grip worker-rollback --target-version v0_initial
paxini-grip worker-status --no-sync                 # confirm active version + SHA-256
```

Corrupted or structurally invalid updates are rejected automatically at startup and the previous release is
re-activated (see `ModelReleaseManager` in `paxini_grip/worker_lifecycle.py`).

## 7. Apple Developer ID signing & notarisation

Unsigned builds are fine for a single internal Mac. For distribution, sign and notarise:

```bash
# one-time: store notary credentials in the login keychain
xcrun notarytool store-credentials "paxini-notary" \
  --apple-id "<apple-id-email>" --team-id "<TEAMID>" --password "<app-specific-password>"

APP="/Applications/Paxini Grip.app"
codesign --deep --force --options runtime --timestamp \
  --sign "Developer ID Application: YOUR ORG NAME (TEAMID)" "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
ditto -c -k --keepParent "$APP" "/tmp/Paxini Grip.zip"
xcrun notarytool submit "/tmp/Paxini Grip.zip" --keychain-profile "paxini-notary" --wait
xcrun stapler staple "$APP"
spctl --assess --type execute --verbose=4 "$APP"
```

`scripts/build_macos_worker_app.py` detects installed `Developer ID Application` identities and writes the
exact commands for this bundle into `Contents/Resources/version_manifest.json` (`signing_commands`).
Never use `xattr -d com.apple.quarantine` or `spctl --master-disable` as a workaround.
