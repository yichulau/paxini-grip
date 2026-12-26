# Paxini Grip __VERSION__ (build __SHA__) — Admin Provisioning Guide

**Standalone macOS Apple Silicon (arm64) build.** You do not need Git, Homebrew, Conda, pyenv, Xcode, or a Python install on the worker Mac. Everything ships inside `Paxini Grip.app`:

| Inside the app | What it is |
| --- | --- |
| `Contents/MacOS/PaxiniGrip` | Native arm64 launcher stub. Starts the bundled interpreter in isolated mode, scrubs `PYTHONPATH` / `PYTHONHOME` / `VIRTUAL_ENV` / `CONDA_*` / `PYENV_VERSION` / `PAXINI_REPO_ROOT`, sources `pilot_config.env` and enforces the Collection-Only Pilot defaults. |
| `Contents/Resources/pilot_config.env` | Bundled default persistent collection-only policy (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`, `PAXINI_ALLOW_AUTO_PROMOTE=0`). Seeded to `~/Library/Application Support/PaxiniGrip/pilot_config.env` on first run. Indonesian builds use `pilot_config.id-ID.env` (adds `PAXINI_DEFAULT_LANGUAGE=id-ID`). |
| `Contents/Resources/runtime/` | Relocatable CPython 3.12 (arm64) with `paxini-grip` installed from a non-editable wheel, plus numpy, scipy, pandas, scikit-learn, rerun-sdk (`Rerun.app` viewer included), pyserial, paxini-sdk, huggingface_hub, Pillow, pyarrow and requests. |
| `Contents/Resources/models/paper_bag_tacnet.npz` | Verified Gen-3 TacNet-91Hz production model (SHA-256 `618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b`). Kept strictly frozen during Collection-Only Pilot mode. |
| `Contents/Resources/quick_start/` | Worker quick-start sheets: `Paxini-Grip-Worker-Quick-Start.pdf` (EN / 中文 / BM) and `Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf` (Bahasa Indonesia, illustrated, 1 page A4). |

> **Collection-Only Pilot Mode (enforced & persistent) + 13-field schema `v2.0.0`.** Online Tier-1 adaptation and automatic promotion stay disabled and are persisted outside the app bundle. Live predictions are **experimental feedback only** — never autonomous production pass/fail decisions. Language settings never change these locks.

---

## 1. Verify the release checksums

```bash
cd /path/to/__VERSION__-__SHA__-standalone
shasum -a 256 -c SHA256SUMS.txt          # every line must print OK
```

## 2. Install (drag and drop)

1. Double-click `Paxini-Grip-__VERSION__-__SHA__-macos-arm64-standalone.dmg`.
2. Drag **Paxini Grip.app** onto the **Applications** shortcut.
3. Eject the disk image. Print the quick-start sheet for each station (A4, 1 page):
   - EN / 中文 / BM stations: `Paxini-Grip-Worker-Quick-Start.pdf`
   - **Indonesian stations: `Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf`**

### First launch and Apple Gatekeeper

- **Signed and notarised build:** opens normally on the first double-click.
- **Interim ad-hoc build:** approve once per Mac via **System Settings → Privacy & Security → Open Anyway**.
  **Never** disable Gatekeeper (`spctl --master-disable`) and **never** strip quarantine attributes.

## 3. Worker language (Bahasa Indonesia · English · 中文 · Bahasa Melayu)

Worker Mode speaks and shows every instruction in **Bahasa Indonesia (`id-ID`)**, English (`en`), 中文 (`zh-CN`) or Bahasa Melayu (`ms-MY`). Aliases are accepted everywhere: `id`, `id-ID`, `id_ID`, `indonesian` → `id`; `en`, `en-US` → `en`; `zh`, `zh-CN` → `zh`; `ms`, `ms-MY`, `bm` → `ms`.

### Precedence (highest first)

| # | Source | Set by |
| --- | --- | --- |
| 1 | `--language id-ID` (alias `--lang`) on `paxini-grip worker` | admin / support, per launch |
| 2 | Saved worker choice `~/Library/Application Support/PaxiniGrip/config/language_preference.json` | the worker, on the **first-launch language screen** or with the **Language** button |
| 3 | `PAXINI_DEFAULT_LANGUAGE=id-ID` environment variable (the launcher exports every key of `pilot_config.env`) | admin |
| 4 | `PAXINI_DEFAULT_LANGUAGE=id-ID` inside `~/Library/Application Support/PaxiniGrip/pilot_config.env` | admin |
| 5 | `provision-worker --language id-ID` (`worker_config.json` → `default_language`) | admin |
| 6 | English | built-in fallback |

All of these live **outside** `Paxini Grip.app`, so they survive restarts, reboots and `.app` upgrades.

### Preconfigure an Indonesian station (one command)

```bash
PXG="/Applications/Paxini Grip.app/Contents/MacOS/PaxiniGrip"
"$PXG" set-default-language id-ID          # writes PAXINI_DEFAULT_LANGUAGE=id-ID into pilot_config.env
"$PXG" provision-worker --device-id glove_id_01 --site-id pabrik_roti_a --language id-ID   # optional, also records it in worker_config.json
```

`set-default-language` keeps every other line of `pilot_config.env` (the collection-only locks) untouched. Add `--reset-worker-choice` to make the first-launch language screen appear again (e.g. when a station is handed to a new team). Source installs can do the same at install time: `PAXINI_DEFAULT_LANGUAGE=id-ID bash scripts/install_worker_macos.sh`.

### First launch

When no worker choice is saved yet, the app opens on a large **language screen** with four tiles — *Bahasa Indonesia · English · 中文 · Bahasa Melayu*. The admin default is preselected and its prompt (“Pilih bahasa Anda”) is spoken first, followed by the other three languages. One tap saves the choice. On a terminal, keys `1`–`4` do the same. If nobody taps within 45 seconds the admin default is kept and saved, so a hands-free worker is never blocked. Use `--no-language-selector` to skip the screen entirely.

### Offline spoken guidance (no internet, no paid services)

Instructions are spoken with the built-in macOS `say` command — fully on-device, zero network, zero paid TTS / translation APIs. The voice is auto-detected per language:

| Language | Preferred voice | Fallback |
| --- | --- | --- |
| Bahasa Indonesia | **Damayanti** (`id_ID`) | any installed `id_ID` voice |
| Bahasa Melayu | Amira (`ms_MY`) | any `ms_MY` voice |
| 中文 | Tingting (`zh_CN`) | any `zh_CN` voice |
| English | Samantha (`en_US`) | any natural `en_*` voice |

Check a station (and optionally render the 11 workflow phrases to audio files):

```bash
"$PXG" voice-check --language id
"$PXG" voice-check --language id --synthesize-dir /tmp/paxini_voice_test
```

If **Damayanti** is missing, install it once (free, then works offline): **System Settings → Accessibility → Spoken Content → System Voice → Manage Voices… → Indonesian → Damayanti**. Without an Indonesian voice the app never reads Indonesian with an English voice; it falls back to distinct offline system sounds plus the big on-screen text. Environment overrides: `PAXINI_VOICE=0` (mute speech, keep sounds), `PAXINI_AUDIO=0` (mute all), `PAXINI_VOICE_ID=Damayanti`, `PAXINI_VOICE_RATE=170`.

The 11 Indonesian workflow phrases: *Silakan hubungkan sarung tangan. · Buka tangan dan jangan bergerak. · Kalibrasi berhasil. · Cubit roti perlahan. · Tahan selama satu setengah detik. · Lepaskan roti. · Sampel berhasil direkam. · Silakan coba lagi. · Lanjutkan ke roti berikutnya. · Semua data berhasil dikirim. · Pekerjaan hari ini selesai.*

## 4. Verify persistent Collection-Only Enforcement & Schema `v2.0.0`

- **Persistent config path:** `~/Library/Application Support/PaxiniGrip/pilot_config.env`
- **Enforced environment variables:** `PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`, `PAXINI_ALLOW_AUTO_PROMOTE=0`
- **Enforced worker CLI arguments:** `--pilot-collection --disable-online-learning` (and `--fallback-model` pointing to the bundled Gen-3 model).
- **Worker collection schema:** `paxini_worker_collection_v2` (`v2.0.0`, 13 canonical field groups).

```bash
"$PXG" --version
"$PXG" --dry-run
"$PXG" --print-effective-config
cat "$HOME/Library/Application Support/PaxiniGrip/pilot_config.env"
"$PXG" worker-status --no-sync
```

Confirm `"collection_only_enforced": true`, `"pilot_collection": true`, `"disable_online_learning": true` and `"bundled_model.sha256": "618add74fba2c50bf3be17b289bea259d6224ab5d87760eafa602177df48614b"`.

## 5. Private Hugging Face provisioning (macOS Keychain, optional)

Workers never type credentials. Use a least-privilege **fine-grained** token (Read `YiChuLau/paxini-factory-model`, Write `YiChuLau/paxini-factory-shifts` only) stored in macOS Keychain:

```bash
read -r -s -p "Enter fine-grained HF worker token: " HF_TOKEN; echo
export HF_TOKEN
"$PXG" provision-worker \
  --device-id glove_id_01 \
  --site-id pabrik_roti_a \
  --language id-ID \
  --model-repo YiChuLau/paxini-factory-model \
  --dataset-repo YiChuLau/paxini-factory-shifts \
  --hf-token-env HF_TOKEN \
  --macos-keychain
unset HF_TOKEN
```

Use `--language en`, `--language zh` or `--language ms` for other stations. **Offline-only stations:** omit the repo / token flags; shifts record locally and the HUD shows “Tersimpan di komputer ini”.

## 6. Where data lives — upgrades, recovery & uninstall

```text
~/Library/Application Support/PaxiniGrip/
  pilot_config.env   Collection-only pilot locks (+ optional PAXINI_DEFAULT_LANGUAGE)
  config/            worker_config.json, batch_tasks.json, language_preference.json
  releases/          Verified model releases + rollback history
  data/shifts/       Recorded 91 Hz physical pinch datasets
  state/             Offline sync queue, batch session journal, hardware calibration state
  logs/              launcher.log
```

- **Clean upgrade:** drag the newer `Paxini Grip.app` into `/Applications` and click **Replace**. Language choice, `pilot_config.env`, datasets and config stay untouched.
- **Model rollback:** `"$PXG" worker-rollback`.
- **Safe uninstall:** `Extras/Uninstall Paxini Grip.command` keeps the data folder unless the admin types `DELETE` twice.

## 7. Physical glove troubleshooting

| Symptom | Action |
| --- | --- |
| No glove detected | Use a **USB-C data cable** (never a 5A e-marked PD charge-only cable such as Hynetek `0x2E99`). Re-seat for 2 seconds. |
| No Indonesian voice | `"$PXG" voice-check --language id`; install **Damayanti** (section 3). |
| Wrong language on screen | Worker taps **Bahasa** / **Language**; or admin runs `"$PXG" set-default-language id-ID --reset-worker-choice`. |
| Inspect ports & runtime | `"$PXG" --dry-run` and `"$PXG" worker-status --no-sync`. |
| App failed to open | `~/Library/Application Support/PaxiniGrip/logs/launcher.log`. |

---

## Panduan pemasangan untuk admin / supervisor (Bahasa Indonesia)

1. **Periksa file:** `shasum -a 256 -c SHA256SUMS.txt` — semua baris harus `OK`.
2. **Pasang aplikasi:** klik dua kali file `.dmg`, seret **Paxini Grip.app** ke folder **Applications**, lalu keluarkan (eject) disk.
3. **Atur bahasa Indonesia:** buka Terminal, jalankan
   `"/Applications/Paxini Grip.app/Contents/MacOS/PaxiniGrip" set-default-language id-ID`
4. **Periksa suara:** jalankan `"/Applications/Paxini Grip.app/Contents/MacOS/PaxiniGrip" voice-check --language id`.
   Jika suara **Damayanti** belum ada: **Pengaturan Sistem → Aksesibilitas → Konten Lisan → Suara Sistem → Kelola Suara… → Indonesia → Damayanti** (gratis, setelah diunduh bekerja tanpa internet).
5. **Cetak panduan cepat:** `Paxini-Grip-Panduan-Cepat-Pekerja-ID.pdf` (1 halaman A4) dan tempel di setiap meja kerja.
6. **Hari pertama pekerja:** aplikasi menampilkan layar **Pilih bahasa Anda** — pekerja cukup menekan **Bahasa Indonesia** sekali. Pilihan ini disimpan dan tetap ada setelah aplikasi ditutup, komputer dinyalakan ulang, atau aplikasi diperbarui.
7. **Kabel:** selalu pakai **kabel data USB-C**, bukan kabel cas 5A.
8. **Tanpa internet:** tidak apa-apa. Data tersimpan aman di komputer dan dikirim otomatis saat internet tersedia (suara: “Semua data berhasil dikirim.”).
9. **Mode uji coba:** pengumpulan data saja. Model tidak memutuskan roti lulus atau gagal, dan tidak belajar otomatis.
