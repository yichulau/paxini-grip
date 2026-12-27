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

## 2. End-to-End User Workflow (Glove → Web → HF → Lightsail)

1. **Connect hardware**:
   - Plug the PaXini GEN4 High-Speed Communication Board (`Paxini__Adapter`, USB VID:PID `28E9:018A`, `ADAPTER_FW02.40`) into your laptop using a **verified USB-C data cable** (do not use 5A e-marked PD charging-only cables).
   - Open your deployed Vercel URL (or `http://localhost:3000` locally) in **desktop Google Chrome or Microsoft Edge**.
2. **Connect glove**:
   - Click **Connect Glove (USB-C)** and pick the PaXini USB serial device in Chrome's chooser.
   - The app opens the port at `921600 8N1`, reads firmware version & active fingertip layout (`85` taxels per finger), and starts resilient `AA 56` auto-push streaming (~91 Hz).
3. **Tare / Calibrate**:
   - Hold your hand open in free air with no pressure on the fingertips and click **Tare / Calibrate (Hand Open)**.
   - Safety invariant: if any fingertip is under load, calibration is refused while preserving prior valid offsets.
4. **Select task & ground-truth label**:
   - Choose the collection task (`freshness` or `product_identity`), set the verified ground-truth labels (`verified_fresh` / `verified_stale` and product SKU), batch ID, and operator ID (automatically pseudonymized to `op_<16hex>`).
   - Enter your **Upload Access Secret** (matches `PAXINI_UPLOAD_ACCESS_SECRET` on Vercel).
5. **Record bread pinches**:
   - Gently pinch and release each bread specimen (~1.0–1.5 s contact).
   - Each accepted pinch is segmented into 6 phases, hashed (`raw_tactile_sha256` & `active_contact_tactile_sha256`), packed into `.npz` + canonical v2.0.0 `_meta.json`, and **immediately persisted to IndexedDB** so a dropped connection or browser refresh never loses data.
   - Use **Undo** if a pinch was mislabelled or accidental (marks the recording undone without losing auditability).
6. **Upload shifts**:
   - Click **Upload Pending Shifts**.
   - Pending real recordings are automatically chunked into self-contained `paxini_factory_shift_v2` `.zip` archives (`<= 3.5 MiB` each, staying under Vercel's ~4.5 MB body limit) and sent to `POST /api/upload`.
   - The server validates auth, inspects the actual `.zip` bytes (blocking mock/synthetic/replay/non-physical recordings and protected baseline paths), uploads to Hugging Face LFS, and commits atomically using `parentCommit` (retrying on `412 Precondition Failed` with content-hash disambiguation so existing shifts and baseline files are **never overwritten**).
   - Recordings are deleted from IndexedDB **only after** HTTP `200` confirmation.
7. **Lightsail sync & candidate training**:
   - Within 5 minutes, Lightsail's `paxini-data-sync.timer` pulls the new `shifts/<date>/<shift_id>.zip` anonymously (tokenless public read), validates schema v2 records, and triggers CPU candidate training once per-task specimen thresholds are met (for `freshness`: >= 8 unique physical specimens total and >= 4 per class). Candidate models remain in strict collection-only mode (`HELD_COLLECTION_ONLY_MODE`) and are never auto-promoted.

---

## 3. Local Development & Testing

```bash
cd web
npm ci
cp .env.example .env.local   # fill PAXINI_HF_WRITE_TOKEN & PAXINI_UPLOAD_ACCESS_SECRET for local upload tests

npm run typecheck            # TypeScript strict check
npm test                     # Vitest unit + integration + Python interop tests (mocks only; never writes to real HF)
npm run build                # Production Next.js build
npm run dev                  # Local dev server at http://localhost:3000
```

---

## 4. Module Interfaces (for Phase 2 Frontend UX)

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
  - `PersistentEpisodeBuffer` (IndexedDB: `saveEpisode`, `listAll`, `listRealPending`, `getStats`, `markUndone`, `deleteConfirmedEpisodes`, `clearMockEpisodes`)
- **`@/lib/upload`**:
  - `flushBufferedShiftsToServer`, `uploadArchivePart`, `MockUploadBlockedError`
- **`@/lib/i18n`**:
  - `CATALOG`, `WORKER_LANGUAGE_CHOICES`, `DEFAULT_LANGUAGE` (`"en"`), `SUPPORTED_LANGUAGES` (`en`, `zh`, `ms`, `id`), `normalizeLanguage`, `t(key, lang, params)`
- **`@/lib/server`** *(server-only; never import into `"use client"` components)*:
  - `loadServerUploadConfig`, `verifyAccessSecret`, `validateShiftRemotePath`, `validateShiftArchiveBytes`, `HfDatasetHubClient`, `handleUploadRequest`, `handleHealthRequest`

---

## 5. Known Limitations

- **Browser support**: Web Serial API requires **desktop Chromium** (Chrome, Edge, Opera, Brave) over HTTPS or `localhost`. Safari, Firefox, and iOS/Android mobile browsers do not expose Web Serial.
- **Multi-board gloves (2 USB cables = 4 fingers)**: Web Serial `requestPort()` authorizes one serial port per user click; connecting two separate High-Speed boards requires clicking connect once per board (a single board with 2–4 fingers connects in one click).
- **Live visualization**: Rerun's `@rerun-io/web-viewer` expects `.rrd` binary stream chunks from a Rust/Python SDK or gRPC/WebSocket bridge rather than zero-backend browser pushes. This collector uses a lightweight 91 Hz 2D Canvas (`LiveTactileCanvas`) so Vercel Hobby requires zero extra servers; Phase 2 UX can enhance or replace the canvas freely.
- **Single-episode size**: Vercel Hobby serverless functions enforce a ~4.5 MB request body limit. Multi-episode shifts are automatically chunked into valid `<= 3.5 MiB` shift `.zip` archives (`_part01.zip`, `_part02.zip`, ...); any single pinch exceeding 4.0 MiB compressed (many minutes of continuous contact) is rejected with `413`.
