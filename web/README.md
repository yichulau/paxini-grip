# Paxini Grip · Web Worker Collector (`web/`)

Vercel-deployable browser collector for the **PaXini GEN4 tactile glove** over the **Web Serial API** (desktop Chrome / Edge). Records 91 Hz 85-taxel bread pinches in schema v2.0.0 (`paxini_factory_shift_v2`), buffers them persistently in IndexedDB, and uploads atomic, non-overwriting shift archives to `shifts/<YYYY-MM-DD>/<shift_id>.zip` in [`YiChuLau/paxini-paper-bag-tactile-91hz`](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz) for Lightsail sync (`deploy/paxini_data_sync.py`) and CPU task candidate training (`paxini_grip/task_training.py`).

- **Collection-only**: no online learning, no model promotion, and no changes to the legacy Gen-3 production model (`models/paper_bag_tacnet.npz`).
- **Desktop Rerun Worker Mode unchanged**: this web app complements — and never replaces — the desktop Rerun Worker Mode.
- **$0 extra spend**: runs entirely on **Vercel Hobby** with zero external databases, queues, or paid blob storage.

---

## 1. Vercel Deployment Setup (Hobby Plan, $0)

1. Go to **Vercel → Add New… → Project** and import `yichulau/paxini-grip`.
2. Configure the Build & Output settings:

| Setting | Value |
| :--- | :--- |
| **Root Directory** | `web` |
| **Framework Preset** | `Next.js` |
| **Install Command** | `npm ci` (or `npm install`) |
| **Build Command** | `npm run build` |
| **Output Directory** | `.next` (Vercel Next.js default) |
| **Node.js Version** | `20.x` or `22.x` (LTS) |

3. Add the **Environment Variables** below under **Settings → Environment Variables** (Production & Preview as needed). Never prefix any secret with `NEXT_PUBLIC_`.

| Variable | Required | Default | Purpose & Minimum Permissions |
| :--- | :--- | :--- | :--- |
| `PAXINI_HF_WRITE_TOKEN` | **Yes** | *(none — fails closed `503`)* | Server-side Hugging Face **fine-grained** token with **Repository → Write access** scoped **strictly** to the single dataset repo `YiChuLau/paxini-paper-bag-tactile-91hz` (no org admin, no model repo write, no user profile scopes). Never exposed to the browser. |
| `PAXINI_UPLOAD_ACCESS_SECRET` | **Yes** | *(none — fails closed `503`)* | Shared access secret (`>= 12` chars; recommend 32+ random chars via `openssl rand -base64 32`) required in `Authorization: Bearer <secret>` (or `X-Paxini-Access-Secret`) so strangers cannot write to the public dataset. Verified with constant-time `crypto.timingSafeEqual`. |
| `PAXINI_HF_DATASET_REPO` | Optional | `YiChuLau/paxini-paper-bag-tactile-91hz` | Target Hugging Face dataset repository ID. Must appear in `PAXINI_HF_DATASET_ALLOWLIST` or the server fails closed (`503`). |
| `PAXINI_HF_DATASET_ALLOWLIST` | Optional | `YiChuLau/paxini-paper-bag-tactile-91hz` | Comma-separated allowlist of dataset repo IDs this server is permitted to write to. |

4. Deploy and verify `GET https://<your-vercel-domain>/api/health`:
   - Returns `200 { "ok": true, "configured": true, "datasetRepo": "YiChuLau/paxini-paper-bag-tactile-91hz", "maxUploadBytes": 4194304 }` when env vars are set.
   - Returns `503 { "ok": false, "configured": false, "missingEnvVars": [...] }` if required secrets are missing.

---

## 2. Worker Guide (Glove → Browser → Public HF Dataset → Lightsail)

The page is a five-step flow. Each step shows a ✓ when it is done, and **Start recording** stays disabled until steps 1–3 are complete. Languages: **English** (default), **Bahasa Indonesia**, **中文** and **Bahasa Melayu**. Use the buttons at the top right; the choice is remembered on that computer.

**Before you start**: use **desktop Google Chrome or Microsoft Edge** on a Windows, macOS or Linux laptop. Phones, tablets, Safari and Firefox cannot talk to the glove. If you open the page in one of those, it says so and only offers Demo mode and uploading recordings saved earlier.

1. **Connect glove**
   - Plug the PaXini GEN4 High-Speed board (`Paxini__Adapter`, USB `28E9:018A`, `ADAPTER_FW02.40`) into the laptop with a **USB-C data cable**. Charge-only 5 A PD cables do not work.
   - Close desktop Worker Mode, or any other tab that has the glove open, first: only one program can use the serial port at a time.
   - Click **Connect Glove (USB-C)** and pick the Paxini device in Chrome's list. The card then shows the fingertips, the firmware and the live data rate (about 91 Hz).
   - If the cable is pulled out, any pinch in progress is discarded and recording stops. Plug the cable back in and the page reconnects by itself (or click **Reconnect glove**). Then calibrate again.
   - Errors tell the worker what to do next: no device picked, port busy, no answer from the board (check the cable), no fingertip sensors (check the ribbon cables), no data for a few seconds, or the sample rate is out of range.
2. **Calibrate**: open your hand fully and hold it in the air. The fingertips must not touch the bread, the bag, the table or each other. Keep still and click **Calibrate (hand open)**; it takes about one second.
   - If any fingertip is under load, calibration is **refused** and the previous valid calibration is kept. If the hand moves during calibration, it asks you to try again.
   - You can recalibrate at any time between pinches (button or **R**).
3. **Ground-truth labels**: choose only labels that were independently verified (batch ticket or supervisor).
   - **Collection task**: `Freshness` needs a verified freshness (`verified_fresh` or `verified_stale`). `Product identity` makes freshness optional ("Not verified").
   - **Product (SKU)**: always required.
   - **Batch ID**: as printed on the batch ticket.
   - **Operator ID**: a worker code such as `worker_07`. Names and emails are rejected. The code is pseudonymized to `op_<16hex>` before anything is stored or uploaded.
   - Changing any label while recording **pauses recording** until the worker presses **Start recording** again, so a recording can never silently carry the wrong label.
4. **Record pinches**: press **Start recording**, or **P**. Then follow the large prompt: *pinch*, *hold*, *release*.
   - **One pinch per bread**, the same rule as desktop Worker Mode. Every accepted pinch becomes the next specimen `<batch>-S0001`, `-S0002`, and so on. Numbering resumes per batch after a reload.
   - Rejected pinches give the Worker Mode reason (too light, too short, too long, too hard, one finger, sensor fault) and are not saved.
   - A live pressure map of the 85 taxels per fingertip shows touch as it happens. It also shows per-finger force, shear, contact area and peak pressure, plus a force meter with the accepted peak range (0.45–22 N).
   - Each accepted pinch is saved **immediately to IndexedDB** on this computer.
   - **Undo** (or **U**) marks the last recording as undone. It is still uploaded for audit with `excluded_from_training=true`, and its specimen number is reused. Undo only works until that recording is uploaded.
5. **Upload**
   - Read the notice: **uploaded recordings are published to the public dataset [`YiChuLau/paxini-paper-bag-tactile-91hz`](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz), which anyone can download**. Tick *"I understand that uploaded recordings are public"*.
   - Enter the **Upload Access Secret** from your supervisor (the `PAXINI_UPLOAD_ACCESS_SECRET` value). This is **never** a Hugging Face token: values that look like `hf_…`, `sk-…` or similar tokens are refused in the browser. The secret is only kept in memory, so you re-enter it after a reload.
   - Click **Upload now**. By default the page also uploads automatically **20 seconds after the last accepted pinch**, which leaves time to Undo. Untick the option to upload only by hand.
   - The **Recordings on this computer** list shows every unsent recording with its specimen, labels and status ("Waiting", "Not sent yet (n tries): reason", "Undone").
   - Recordings are deleted from the browser **only after** the server confirms the upload with HTTP 200 or a duplicate match. A wrong secret (401), an unconfigured server (503), no internet, or a rejected archive keeps everything on the computer and shows what to do. Lost connections are retried automatically when the browser comes back online.
   - Unsent recordings survive reloads and crashes. On the next visit a banner says how many were found. The page also asks before closing or reloading while a pinch, save or upload is in progress or unsent recordings exist.
   - **Download backup (.zip)** saves a complete `paxini_factory_shift_v2` archive of all unsent recordings to a file, without removing them from the queue. Use it if uploading is impossible.
6. **Lightsail sync & candidate training** (automatic on Lightsail; no action required from the worker):
   - **Data sync (`paxini-data-sync.timer`, every 5 minutes)**: runs `deploy/paxini_data_sync.py` to pull new `shifts/<YYYY-MM-DD>/*.zip` archives anonymously (no `HF_TOKEN` needed) from `YiChuLau/paxini-paper-bag-tactile-91hz`, deduplicate by zip SHA-256 and `raw_tactile_sha256` / `active_contact_tactile_sha256`, reconcile cross-archive `corrections.jsonl` / worker undos, evaluate per-task specimen gates, and write `/var/lib/paxini/state/sync_state.json`.
   - **Per-task training triggers (`deploy/paxini_data_sync.py` + `paxini_grip/task_schema.py`)**:
     - `freshness`: triggers when `task_dataset_changed` is true and there are **>= 8 unique physical specimens total** with **>= 4 per class** across both `verified_fresh` and `verified_stale`.
     - `product_identity`: triggers when `task_dataset_changed` is true and there are **>= 6 unique physical specimens total** with **>= 2 per SKU** across **>= 2 SKUs** (including worker-eligible episodes).
     - `proofing_condition` & `texture_firmness`: gated (`INSUFFICIENT_DATA` reported with exact counts needed until enabled and thresholds are met).
     - Legacy Gen-3 product retraining keeps its separate `PAXINI_NEW_SPECIMEN_TRIGGER=100` unique-specimen threshold; task-scoped candidate training runs via `--tasks-only` even below 100 specimens.
   - **Scheduled & manual training (`paxini-trainer.timer`, nightly 23:02 MYT)**: runs `deploy/paxini_trainer.py` → `scripts/continuous_train.py --pilot-collection-only` in strict collection-only pilot mode (`PAXINI_PILOT_COLLECTION_ONLY=1`, `PAXINI_HF_PUSH_ENABLED=false`). To run immediately on Lightsail instead of waiting for 23:02 MYT, an operator can run `sudo systemctl start paxini-data-sync.service && sudo systemctl start paxini-trainer.service` (or `sudo -u paxini /usr/local/bin/paxini-train --pull-hf --tasks-only`).
   - **Outputs & safety**: candidates are written to `/var/lib/paxini/models/tasks/<task>/candidates/gen_NNN_<task>_tacnet.npz` with status `HELD_COLLECTION_ONLY_MODE` (never auto-promoted; `active/` stays empty), summarized in `/var/lib/paxini/reports/TASK_CANDIDATES_REPORT.md` and `/var/lib/paxini/reports/task_training_summary.json`, while the Gen-3 production model `paper_bag_tacnet.npz` stays untouched.

### Demo mode (cannot upload)

**Demo Mode (No Upload)** streams synthetic frames (`isMock: true`, `sourceProvenance: "synthetic_fixture"`) so workers can practise the flow, including calibration, labels, simulated soft and firm pinches, and undo.

Demo mode is separated from the real upload path in four ways:

- It has a purple striped **DEMO** banner and badge.
- Demo recordings live in a **separate IndexedDB database** (`paxini_web_collector_demo_v1`).
- The Upload step is replaced with *"recordings stay in this browser and can never be uploaded"*.
- Synthetic data is also blocked by the browser upload client (`MockUploadBlockedError`) and by the server (`400`).

Click **Exit demo** to return to the real glove flow. Real unsent recordings are not affected.

### Keyboard shortcuts (same as Worker Mode)

| Key | Action |
| :-- | :-- |
| `P` | Start / pause recording |
| `U` | Undo last recording |
| `R` | Recalibrate |

---

## 3. Local Development & Testing

```bash
cd web
npm ci
cp .env.example .env.local   # fill PAXINI_HF_WRITE_TOKEN & PAXINI_UPLOAD_ACCESS_SECRET for local upload tests

npm run typecheck            # TypeScript strict check
npm test                     # Vitest: protocol, capture, archive, upload client, collector logic, server, Python interop (mocks only; never writes to real HF)
npm run build                # Production Next.js build
npm run dev                  # Local dev server at http://localhost:3000
```

Optional browser smoke test of the whole worker flow. It uses a fake GEN4 board on `navigator.serial`, mocks every `/api/*` call inside the browser and blocks all external traffic, so it **never uploads anywhere**. It needs Playwright installed globally; it is not a project dependency.

```bash
npm run build && npx next start -p 3311 &
NODE_PATH="$(npm root -g)" node e2e/smoke.cjs http://localhost:3311   # screenshots -> e2e/shots/ (gitignored)
```

---

## 4. Module Interfaces

All client-safe modules are re-exported from `@/lib` (`web/src/lib/index.ts`):

- **`@/lib/protocol`**:
  - `isWebSerialSupported()`, `requestPaxiniPort()`, `HighSpeedWebSerialBoard` (handshake, `hardwareCalibrate()`, resilient `startStreaming()`, `stopStreaming()`, `close()`)
  - Pure codec: `computeLrc`, `verifyLrc`, `buildHsRequest`, `buildHsCalibrateFrame`, `parseHsResponse`, `parseAutoPush`, `parseActiveModules`, `buildAutoPushConfig`, `decodeAutoPushFrame`, `HighSpeedFrameFramer`
  - `MockGen4Stream` (explicit demo mode; always stamps `isMock: true` & `sourceProvenance: "synthetic_fixture"`, strictly blocked from upload)
- **`@/lib/capture`**:
  - `isFingertipContact`, `computeContactMetrics`, `countLoadingCrackleDrops`
  - `SafeCalibrationManager` (load-refusal safety invariant + drift check + software tare)
  - `SixPhasePinchCapture`, `segmentSixPhases`
- **`@/lib/archive`**:
  - `buildEpisodeBundle`, `packShiftArchive`, `chunkEpisodesIntoShiftArchives`
  - `encodeNpy`, `buildEpisodeNpz`, `computeRawTactileSha256`, `computeActiveContactTactileSha256`
  - Task & label constants: `FRESHNESS_LABELS`, `KNOWN_PRODUCT_IDENTITIES`, `PROOFING_CONDITION_LABELS`, `TEXTURE_FIRMNESS_LABELS`
- **`@/lib/storage`**:
  - `PersistentEpisodeBuffer` (IndexedDB: `saveEpisode`, `listAll`, `listRealPending`, `getStats`, `markUndone`, `deleteConfirmedEpisodes`, `clearMockEpisodes`), `REAL_EPISODE_DB_NAME`, `DEMO_EPISODE_DB_NAME`, `requestPersistentStorage`
- **`@/lib/upload`**:
  - `flushBufferedShiftsToServer` (pseudonymizes `worker_id`, isolates per-shift failures, holds back oversized episodes, stops early on 401/503/offline), `uploadArchivePart`, `UploadHttpError`, `classifyUploadError`, `buildLocalBackupArchives`, `MockUploadBlockedError`
- **`@/lib/collector`** (worker UX logic):
  - `detectBrowserSupport`, `gloveUnsupportedReasonKey`, `validateLabelForm`, `labelSignature`, `specimenIdFor`, `nextSpecimenIndex`, `looksLikeForeignToken`, `describeConnectError`, `uploadFailureKey`, `toPendingRow`
- **`@/lib/i18n`**:
  - `CATALOG`, `WORKER_LANGUAGE_CHOICES`, `DEFAULT_LANGUAGE` (`"en"`), `SUPPORTED_LANGUAGES` (`en`, `zh`, `ms`, `id`), `normalizeLanguage`, `t(key, lang, params)`
- **`@/lib/server`** *(server-only; never import into `"use client"` components)*:
  - `loadServerUploadConfig`, `verifyAccessSecret`, `validateShiftRemotePath`, `validateShiftArchiveBytes`, `HfDatasetHubClient`, `handleUploadRequest`, `handleHealthRequest`

---

## 5. Known Limitations

- **Browser support**: Web Serial API requires **desktop Chromium** (Chrome, Edge, Opera, Brave) over HTTPS or `localhost`. Safari, Firefox, and iOS/Android mobile browsers do not expose Web Serial.
- **Multi-board gloves (2 USB cables = 4 fingers)**: Web Serial `requestPort()` authorizes one serial port per user click; connecting two separate High-Speed boards requires clicking connect once per board (a single board with 2–4 fingers connects in one click).
- **Live visualization**: Rerun's `@rerun-io/web-viewer` expects `.rrd` binary stream chunks from a Rust/Python SDK or gRPC/WebSocket bridge rather than zero-backend browser pushes. This collector uses a lightweight 91 Hz 2D Canvas (`LiveTactileCanvas`) so Vercel Hobby requires zero extra servers; The worker UI keeps this canvas (live per-taxel pressure map plus per-finger Fz, Fxy, contact area and peak kPa); desktop Worker Mode keeps the full Rerun viewer.
- **Episode size is bounded, so a normal recording always fits one upload**: Vercel Hobby limits request bodies to about 4.5 MB.
  - Multi-episode shifts are automatically split into valid archives of at most 3.5 MB each (`_part01.zip`, `_part02.zip`, ...).
  - A single pinch is capped twice: contact longer than 4.5 s is rejected as *too long* and not saved, and a hard cap of 1000 frames per capture (about 11 s) applies even if timestamps stall.
  - A worst-case, incompressible 4-finger × 85-taxel episode at that cap packs well under 3.5 MB (`tests/collectorLogic.test.ts`).
  - If an episode ever exceeds the part limit anyway, it is **held back on the computer** (shown as "Not sent yet") instead of being dropped or blocking other uploads, and **Download backup** exports it.
- **Auto-upload and Undo**: Undo only works before a recording is uploaded. Auto-upload waits 20 s after the last pinch; untick it for manual-only uploads.
- **Several archives per shift**: each upload of a shift creates its own archive. When content differs, the server stores it under a content-hash-suffixed path instead of overwriting. Lightsail deduplicates by zip SHA-256 and `raw_tactile_sha256`, so this is safe.
- **Access secret is per tab**: it is kept in memory only and is never written to storage; re-enter it after a reload.
