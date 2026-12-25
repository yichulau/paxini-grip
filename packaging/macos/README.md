# macOS Worker Packaging & Provisioning Guide (`Paxini Grip.app`)

This packaging system cleanly separates **one-time administrative setup** from **everyday zero-terminal factory worker operation**.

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

## 2. One-Time Administrative Setup & Provisioning

### A. Install Runtime & Build `Paxini Grip.app`
```bash
bash scripts/install_worker_macos.sh
```
Or build the `.app` bundle directly into `dist/` without installing to `/Applications`:
```bash
.venv/bin/python scripts/build_macos_worker_app.py --out dist
```

### B. Provision Workstation Metadata & Optional Private HF Token
Workers never enter API keys, serial ports, or repo URLs. An administrator runs once per workstation:
```bash
export HF_TOKEN="<fine-grained-private-hf-token>"
.venv/bin/paxini-grip provision-worker \
  --device-id glove_01 \
  --site-id bakery_line_a \
  --language en \
  --model-repo YiChuLau/paxini-factory-model \
  --dataset-repo YiChuLau/paxini-factory-shifts \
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
