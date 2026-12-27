# Paxini Grip __VERSION__ (build __SHA__) — Windows x64 Admin Provisioning Guide

**Standalone Windows x64 (64-bit) installer — zero Python, zero Git, zero terminal, zero Windows Admin UAC prompt.**
Everything ships inside `%LOCALAPPDATA%\Programs\Paxini Grip\`:

| Inside the install folder | What it is |
| --- | --- |
| `PaxiniGrip.exe` | Native Win32 GUI launcher (`/SUBSYSTEM:WINDOWS`, **zero console window**). Scrubs `PYTHONPATH` / `PYTHONHOME` / `VIRTUAL_ENV` / `CONDA_*` / `PYENV_*` / `PAXINI_REPO_ROOT`, enforces Collection-Only Pilot defaults, and starts bundled `runtime\pythonw.exe -I -B`. |
| `PaxiniGripCLI.exe` | Native Win32 console launcher (`/SUBSYSTEM:CONSOLE`) for admin & verification commands (`--version`, `--dry-run`, `--print-effective-config`, `worker-status`, `voice-check`, `set-default-language`, `provision-worker`). |
| `resources\pilot_config.env` | Bundled default persistent collection-only policy (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`, `PAXINI_ALLOW_AUTO_PROMOTE=0`). Seeded to `%LOCALAPPDATA%\PaxiniGrip\pilot_config.env` on first run and tamper-protected on every launch. |
| `resources\runtime\` | Relocatable CPython 3.12 (`python-build-standalone` `x86_64-pc-windows-msvc`) with `paxini-grip` installed from a non-editable wheel, plus `rerun-sdk` (`rerun.exe` viewer included), `numpy`, `scipy`, `pandas`, `scikit-learn`, `pyserial`, `paxini-sdk`, `huggingface_hub`, `Pillow`, `pyarrow`, and `requests`. |
| `resources\models\paper_bag_tacnet.npz` | Verified Gen-3 TacNet-91Hz production model (SHA-256 `618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b`). Kept strictly frozen during Collection-Only Pilot mode. |
| `resources\quick_start\` | Worker quick-start sheets: `Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf` / `.html` (Bahasa Indonesia, 1 page A4) and `Paxini-Grip-Worker-Quick-Start.html` (EN / 中文 / BM). |

> **Collection-Only Pilot Mode (enforced & persistent) + 13-field schema `v2.0.0`.** Online Tier-1 adaptation and automatic promotion stay disabled and are persisted outside the install folder at `%LOCALAPPDATA%\PaxiniGrip\pilot_config.env`. Live predictions are **experimental feedback only** — never autonomous production pass/fail decisions. Language settings never change these locks.

---

## 1. Verify the release checksums (PowerShell)

```powershell
Get-FileHash .\Paxini-Grip-Setup-__VERSION__-__SHA__-win64.exe -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

Confirm the hash matches `SHA256SUMS.txt`.

## 2. Install (double-click, zero UAC admin prompt)

1. Double-click **`Paxini-Grip-Setup-__VERSION__-__SHA__-win64.exe`**.
   - Installs per-user into `%LOCALAPPDATA%\Programs\Paxini Grip` (`PrivilegesRequired=lowest` — no Administrator password needed).
   - Creates a **Paxini Grip** Desktop shortcut and Start Menu entries.
2. Print the quick-start sheet for each station (A4, 1 page):
   - **Indonesian stations:** `resources\quick_start\Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf`
   - EN / 中文 / BM stations: `resources\quick_start\Paxini-Grip-Worker-Quick-Start.html`

Silent / scripted fleet deployment:

```powershell
.\Paxini-Grip-Setup-__VERSION__-__SHA__-win64.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
```

## 3. Worker language (Bahasa Indonesia · English · 中文 · Bahasa Melayu)

Worker Mode displays a **persistent 4-tile native-name language bar** throughout operation (and a large 4-tile selector on first launch). Aliases accepted everywhere: `id`, `id-ID`, `id_ID`, `indonesian` → `id`; `en`, `en-US` → `en`; `zh`, `zh-CN` → `zh`; `ms`, `ms-MY`, `bm` → `ms`.

### Preconfigure an Indonesian station (one PowerShell command)

```powershell
$PXG = "$env:LOCALAPPDATA\Programs\Paxini Grip\PaxiniGripCLI.exe"
& $PXG set-default-language id-ID
& $PXG provision-worker --device-id glove_id_01 --site-id pabrik_roti_a --language id-ID
```

Omitting `--hf-token-env` keeps the station in safe local-only mode (shifts stay queued locally in `%LOCALAPPDATA%\PaxiniGrip\state\sync_queue.json` with no sync error until a fine-grained dataset write token is provisioned in Section 6; pass `--dataset-repo ""` to disable dataset sync permanently). `set-default-language` preserves all Collection-Only Pilot locks in `%LOCALAPPDATA%\PaxiniGrip\pilot_config.env`. Add `--reset-worker-choice` to show the first-launch language screen again when reassigning a workstation.

### Offline spoken guidance on Windows (no internet, no paid services)

Instructions are spoken 100% offline using native Windows speech synthesis (SAPI5 `System.Speech` + Windows 10/11 WinRT/OneCore voices such as **Microsoft Andika** / **Microsoft Gadis** for `id-ID`). Text is passed via Base64 UTF-8 JSON with `CREATE_NO_WINDOW` (zero console popup, zero shell interpolation).

Check installed offline voices on a Windows station:

```powershell
& $PXG voice-check --language id
& $PXG voice-check --language en
& $PXG voice-check --language en --synthesize-dir "$env:TEMP\paxini_voice_test"
```

If no Indonesian (`id-ID`) voice is installed on Windows 10/11, install it once (free, then works completely offline):
**Settings → Time & language → Speech → Manage voices → Add voices → Indonesian**.

Without an Indonesian voice installed, Paxini Grip **never** reads Indonesian with an English voice — it falls back cleanly to distinct offline Windows `winsound` earcons plus the large on-screen Indonesian text. Environment overrides: `PAXINI_VOICE=0` (mute speech, keep earcons), `PAXINI_AUDIO=0` (mute all), `PAXINI_VOICE_ID="Microsoft Andika"`, `PAXINI_VOICE_RATE=170`.

## 4. Verify persistent Collection-Only Enforcement & Gen-3 Model Integrity

```powershell
$PXG = "$env:LOCALAPPDATA\Programs\Paxini Grip\PaxiniGripCLI.exe"
& $PXG --version
& $PXG --dry-run
& $PXG --print-effective-config
Get-Content "$env:LOCALAPPDATA\PaxiniGrip\pilot_config.env"
& $PXG worker-status --no-sync
```

Confirm:
- `"ok": true`
- `"collection_only_enforced": true`
- `"pilot_collection": true`, `"disable_online_learning": true`, `"allow_auto_promote": false`
- `"bundled_model.sha256": "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"`

## 5. USB-C / Serial PaXini GEN4 Glove Detection on Windows

- Plug the PaXini GEN4 board into a USB port using a **verified USB-C data cable** (never a 5A PD charging-only cable such as Hynetek `0x2E99`).
- Windows automatically enumerates USB-CDC (`VID_28E9&PID_018A`) and USB-serial bridge adapters (FTDI, Silicon Labs CP210x, WCH CH340) as `COM*` ports.
- Paxini Grip automatically discovers and prioritizes confirmed PaXini `COM*` ports — workers never select a COM port manually.
- Verify detected ports via `& $PXG --dry-run` (see `hardware_detection.candidate_ports`).

## 6. Hugging Face dataset sync provisioning (dataset-only, no model repo needed)

Workers never enter API keys. Only **one** fine-grained write token scoped exclusively to the public dataset `YiChuLau/paxini-paper-bag-tactile-91hz` is needed on the Windows workstation. Worker shifts upload under `shifts/<YYYY-MM-DD>/<shift_id>.zip` (with collision protection so baseline `paper_bag_joint_391.zip`, `data/`, `README.md`, and earlier shift archives are never overwritten):

```powershell
$env:HF_TOKEN = "<fine-grained-write-token-for-paxini-paper-bag-tactile-91hz>"
& $PXG provision-worker `
  --device-id glove_win_01 `
  --site-id pabrik_roti_a `
  --language id-ID `
  --dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz `
  --hf-token-env HF_TOKEN
Remove-Item Env:HF_TOKEN
```

(`--dataset-repo` defaults to `YiChuLau/paxini-paper-bag-tactile-91hz`; `--model-repo` is not required.)

To immediately discover and upload any shifts recorded offline or before provisioning:

```powershell
& $PXG worker-sync
```

Offline-only stations: pass `--dataset-repo ""` and omit `--hf-token-env`; shifts stay safely on disk in `%LOCALAPPDATA%\PaxiniGrip\data\shifts\`.

## 7. Where data lives — upgrades, recovery & uninstall

```text
%LOCALAPPDATA%\PaxiniGrip\
  pilot_config.env   Collection-only pilot locks (+ optional PAXINI_DEFAULT_LANGUAGE)
  config\            worker_config.json, batch_tasks.json, language_preference.json
  releases\          Verified model releases + rollback history
  data\shifts\       Recorded 91 Hz physical pinch datasets
  state\             Offline sync queue, batch session journal, hardware calibration state
  logs\              launcher.log
```

- **Clean upgrade:** run the newer `Paxini-Grip-Setup-*.exe`. Worker recordings, `pilot_config.env`, and language preferences in `%LOCALAPPDATA%\PaxiniGrip\` stay untouched.
- **Upgrading from `0.1.0-209ee3b` (re-provisioning required for public dataset sync):** because `%LOCALAPPDATA%\PaxiniGrip\config\worker_config.json` is preserved across upgrades, stations previously provisioned on `0.1.0-209ee3b` may still retain `hf_dataset_repo="YiChuLau/paxini-factory-shifts"` or `hf_model_repo="YiChuLau/paxini-factory-model"`. After installing the new build, re-run Section 6's `provision-worker` command (with `--dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz`, no `--model-repo`, and the single fine-grained write token via `--hf-token-env HF_TOKEN`), then run `& $PXG worker-sync` (or open `PaxiniGrip.exe`) to switch repos and upload any shifts recorded earlier.
- **Model rollback:** `& $PXG worker-rollback`.
- **Clean uninstall:** use **Settings → Apps → Paxini Grip → Uninstall** (or `%LOCALAPPDATA%\Programs\Paxini Grip\unins000.exe /VERYSILENT`). Removes program files cleanly while preserving recorded shifts in `%LOCALAPPDATA%\PaxiniGrip\`.
