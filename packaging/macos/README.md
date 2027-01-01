# macOS Worker Packaging & Provisioning Guide (`Paxini Grip.app`)

This packaging system cleanly separates **one-time administrative setup** from **everyday zero-terminal factory worker operation**.

---

## 0. Standalone `.dmg` release (recommended — zero dev dependencies on the worker Mac)

```bash
bash packaging/macos/make_release.sh            # -> ~/paxini-grip-releases/<ver>-<sha7>-standalone/
bash packaging/macos/selfcheck_dmg.sh <dmg>     # mount, copy, run with env -i / stripped PATH
bash packaging/macos/sign_and_notarize_macos.sh <dmg> --check        # signing preflight
bash packaging/macos/sign_and_notarize_macos.sh <dmg> --adhoc-test   # hardened-runtime rehearsal
```

| File | Purpose |
| --- | --- |
| `build_standalone_dmg.sh` | Copies a relocatable python-build-standalone CPython 3.12 arm64 into `Paxini Grip.app/Contents/Resources/runtime/`, installs the `paxini-grip` wheel built from `git archive HEAD` (never editable) plus all runtime deps (binary wheels only), slims the runtime, rewrites shebangs to bundle-relative trampolines, deletes dead absolute rpaths, runs a host-path leak audit, bundles `pilot_config.env` + `pilot_config.id-ID.env` + `quick_start/` sheets (EN/中文/BM + Bahasa Indonesia), writes `Info.plist` + `BUILD_INFO.json`, bundles the Gen-3 model (SHA-256 `618add74…`), and builds a UDZO `.dmg` with an `Applications` symlink and `Extras/`. |
| `launcher/PaxiniGrip.c` | Native arm64 `Contents/MacOS/PaxiniGrip` stub: isolated env (`-I`, `PYTHONNOUSERSITE=1`, scrubbed `PYTHON*`/`VIRTUAL_ENV`/`CONDA_*`/`PAXINI_REPO_ROOT`), enforces Collection-Only Pilot locks (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_DISABLE_ONLINE_LEARNING=1`, `PAXINI_ALLOW_AUTO_PROMOTE=0`), then exec of the bundled interpreter. |
| `launcher/paxini_app_launcher.py` | Seeds/repairs `~/Library/Application Support/PaxiniGrip/pilot_config.env`, enforces Collection-Only Pilot locks and exports `PAXINI_DEFAULT_LANGUAGE`. No args / `-psn_*` → Worker Mode with `--pilot-collection --disable-online-learning` (logs to `~/Library/Application Support/PaxiniGrip/logs/launcher.log`). `--dry-run` → read-only self-test JSON (including pilot policy & `pilot_config.env`). `--print-effective-config` → effective pilot config & language JSON. Any other args go straight to the `paxini-grip` CLI, with the bundled model injected and `--no-pilot-collection` stripped. |
| `Uninstall Paxini Grip.command` | Moves the app to the Trash. Worker data is kept unless the admin types `DELETE` and then confirms. |
| `entitlements.plist`, `sign_and_notarize_macos.sh` | Developer ID signing kit: bottom-up `codesign --options runtime --timestamp`, then `notarytool --wait`, `stapler` and `spctl`. |
| `quick_start/` | 1-page A4 worker sheets (EN/中文/BM + Bahasa Indonesia HTML sources, `render_quick_start.sh`, and `check_quick_start.py` layout/1-page verifier). |
| `ADMIN_PROVISIONING.md` | Admin guide shipped with every release. |

The legacy venv-based flow below (`scripts/install_worker_macos.sh`) still works for developer machines. It needs a repo checkout and an editable install, so do not use it for worker laptops.

---

## 1. Everyday Worker Experience (Zero Terminal)
1. Plug in the PaXini GEN4 USB-C tactile glove (use a verified USB data cable, never a 5A PD charging-only cable).
2. Double-click **`Paxini Grip.app`** in `/Applications` (or `~/Applications`).
3. The launcher automatically:
   - Validates the Python/Rerun runtime, writable directories, and disk space.
   - Loads the verified active `TacNet-91Hz` model (from local release cache or optional private Hugging Face sync, with SHA-256 + inference self-test and automatic rollback on failure).
   - Checks for updates non-blockingly (fully offline-compatible).
   - Auto-discovers connected PaXini boards & fingertips (zero manual serial port selection).
   - Guides the worker through open-hand calibration and bread inspection in **100% Rerun**.

---

### Worker language & quick-start sheets
- First launch shows a large 4-tile language screen (**Bahasa Indonesia** · English · 中文 · Bahasa Melayu); the choice is
  saved in `~/Library/Application Support/PaxiniGrip/config/language_preference.json` (outside the `.app`).
- Admin default: `paxini-grip set-default-language id-ID` (writes `PAXINI_DEFAULT_LANGUAGE` into `pilot_config.env`;
  templates: [`pilot_config.env`](pilot_config.env), [`pilot_config.id-ID.env`](pilot_config.id-ID.env)).
- Offline spoken guidance with macOS `say` (Damayanti for `id-ID`): `paxini-grip voice-check --language id`.
- Quick-start sheets: `bash packaging/macos/quick_start/render_quick_start.sh <out> <version> <sha7>` renders and verifies
  (exactly 1 A4 page, no overflow) the EN/中文/BM sheet **and** the Indonesian sheet; `build_macos_worker_app.py` bundles the
  rendered sheets from `docs/quick_start/` into `Contents/Resources/quick_start/`.
- Standalone DMG admin guide template: [`ADMIN_PROVISIONING.md`](ADMIN_PROVISIONING.md).

## 2. One-Time Administrative Setup & Provisioning

### A. Install Runtime & Build `Paxini Grip.app`
```bash
bash scripts/install_worker_macos.sh
```
Or build the `.app` bundle directly into `dist/` without installing to `/Applications`:
```bash
.venv/bin/python scripts/build_macos_worker_app.py --out dist
```

### B. Provision Workstation Metadata & Optional HF Dataset Write Token
Workers never enter API keys, serial ports, or repo URLs. An administrator runs once per workstation:
```bash
export HF_TOKEN="<fine-grained-write-token-for-paxini-paper-bag-tactile-91hz>"
.venv/bin/paxini-grip provision-worker \
  --device-id glove_01 \
  --site-id bakery_line_a \
  --language id-ID \
  --dataset-repo YiChuLau/paxini-paper-bag-tactile-91hz \
  --hf-token-env HF_TOKEN
```
- Non-secret config (`device_id`, `site_id`, `default_language`, `product_catalog`, repo IDs) is written to:
  `~/Library/Application Support/PaxiniGrip/config/worker_config.json`
- Optional private token is written ONLY to:
  `~/Library/Application Support/PaxiniGrip/secrets/credentials.json` (`0600` file inside `0700` dir), or macOS login Keychain with `--macos-keychain`.

### C. Diagnostics & Versioned Rollback
```bash
# Check environment, active model release, and auto-detected hardware (zero secrets printed)
.venv/bin/paxini-grip worker-status

# Roll back atomically to the previous known-good model & config release
.venv/bin/paxini-grip worker-rollback
```

---

## 3. Code Signing, Notarization & Gatekeeper Compliance

**Security invariant:** Paxini Grip packaging **never** strips `com.apple.quarantine` attributes (`xattr -d`) or disables macOS Gatekeeper (`spctl --master-disable`).

When building on a machine without an Apple Developer ID certificate, `build_macos_worker_app.py` produces a clean interim local-use `Paxini Grip.app` bundle. Before distributing externally or across managed macOS fleets, sign and notarize with an Apple **Developer ID Application** certificate:

```bash
IDENTITY="Developer ID Application: YOUR ORG NAME (TEAMID)"
APP="dist/Paxini Grip.app"
ZIP="dist/Paxini Grip.zip"

codesign --deep --force --options runtime --timestamp --sign "$IDENTITY" "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
ditto -c -k --keepParent "$APP" "$ZIP"
xcrun notarytool submit "$ZIP" --keychain-profile "paxini-notary" --wait
xcrun stapler staple "$APP"
spctl --assess --type execute --verbose=4 "$APP"
```
