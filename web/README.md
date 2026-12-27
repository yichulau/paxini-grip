# Paxini Grip · Web Worker Collector (`web/`)

Vercel-deployable **Rerun-only (`@rerun-io/web-viewer`)** browser collector for the **PaXini GEN4 tactile glove** over the **Web Serial API** (desktop Chrome / Edge). Opens directly into a full-screen Rerun Worker Mode interface matching `paxini_grip/worker_mode.py` & `paxini_grip/rerun_ui.py`, records 91 Hz 85-taxel bread pinches in schema v2.0.0 (`paxini_factory_shift_v2`), buffers them persistently in IndexedDB, and uploads atomic, non-overwriting shift archives to `shifts/<YYYY-MM-DD>/<shift_id>.zip` in [`YiChuLau/paxini-paper-bag-tactile-91hz`](https://huggingface.co/datasets/YiChuLau/paxini-paper-bag-tactile-91hz).

- **100% Rerun visualization**: `@rerun-io/web-viewer@0.47.0` driven client-side via `WebViewer.openChannel()` and a Rust WASM RRD encoder (`web/rrd-encoder-wasm`, pinned to Rerun Rust crates `=0.47.0`).
- **Collection-only**: no online learning, no model promotion, and no changes to the legacy Gen-3 production model (`models/paper_bag_tacnet.npz`).
- **$0 extra spend**: runs entirely on **Vercel Hobby** with zero extra backend servers, databases, or paid blob storage.

---

## 1. Architecture (Client-Side RRD Streaming & Bounded Memory)

| Layer | Implementation |
| :--- | :--- |
| **Viewer** | `@rerun-io/web-viewer` pinned exact `0.47.0`, mounted full-screen via `next/dynamic(..., { ssr: false })`. Next.js webpack emits a single content-hashed `/_next/static/media/re_viewer_bg.<hash>.wasm`. |
| **RRD & Blueprint Encoder** | `web/rrd-encoder-wasm/` built on official Rerun `=0.47.0` crates (`re_log_encoding`, `re_log_types`, `re_chunk`, `re_sdk_types`) compiled to `wasm32-unknown-unknown` (`public/rerun/rrd_encoder_bg.wasm`, committed so Vercel's Node-only build needs no `rustc`). Rebuild reproducibly via `npm run build:rrd-wasm`. |
| **Streaming** | `RerunWorkerStreamController` opens a `LogChannel` (`viewer.openChannel(...)`) and pushes official `RRF2` RRD chunks for the Worker Mode blueprint, 85-taxel 3D curved fingertip domes (`Points3D` + `Arrows3D`), overlaid `Fz`/`Fxy`/`Area` `Scalars`, `TextDocument` status HUD, high-contrast `Image` instruction banner, and clickable control/language `Image` tiles. |
| **In-Rerun Actions** | Clicking tiles inside Rerun fires `viewer.on("selection_change", ...)`; each clicked tile swaps its entity path (`worker/controls/<key>/<token>`) via `Clear::flat()` + new static `Image` so repeated clicks always fire. |
| **Bounded Memory** | Viewer `memoryLimit: "512MiB"`, live visual frame throttling at **20 Hz** (while Web Serial capture + calibration + pinch QC stay at full **91 Hz**), deduplicated HUD/tile encoding, and automatic channel/recording recycling every 18,000 visual frames (~15 min). |
| **Minimal HTML Chrome** | Single 44 px top bar containing ONLY controls Rerun cannot provide: Web Serial `Connect Glove` / `Disconnect`, `Demo Mode` toggle, `Batch ID` & `Operator ID` text inputs, and `Upload now` / `Download backup (.zip)` trigger. |

---

## 2. Vercel Deployment Setup (Hobby Plan, $0)

| Setting | Value |
| :--- | :--- |
| **Root Directory** | `web` |
| **Framework Preset** | `Next.js` |
| **Install Command** | `npm ci` |
| **Build Command** | `npm run build` |
| **Node.js Version** | `20.x` or `22.x` (LTS) |

### Environment Variables (server-side only; NEVER prefix with `NEXT_PUBLIC_`)

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `PAXINI_HF_WRITE_TOKEN` | **Yes** | *(none — fails closed `503`)* | Fine-grained Hugging Face token with write access scoped strictly to `YiChuLau/paxini-paper-bag-tactile-91hz`. |
| `PAXINI_HF_DATASET_REPO` | Optional | `YiChuLau/paxini-paper-bag-tactile-91hz` | Target Hugging Face dataset repo ID (must appear in `PAXINI_HF_DATASET_ALLOWLIST`). |
| `PAXINI_HF_DATASET_ALLOWLIST` | Optional | `YiChuLau/paxini-paper-bag-tactile-91hz` | Comma-separated allowlist of permitted dataset repos. |

Verify deployment via `GET /api/health` (`200` when configured, `503` fail-closed otherwise).

---

## 3. Worker Controls & Shortcuts

- **Inside Rerun (clickable tiles via `selection_change`)**:
  - `Calibrate / Recalibrate`, `Start recording / Pause`, `Undo`, `Task` (Freshness / Product), `Verified condition`, `Product (SKU)`, plus `Simulate soft pinch` / `Simulate firm pinch` in Demo mode.
  - Persistent direct-select native language bar: **Bahasa Indonesia**, **English**, **中文**, **Bahasa Melayu**.
- **Keyboard shortcuts**: `P` start/pause · `U` undo · `R` recalibrate · `1`–`4` direct language select · `L` cycle language.

---

## 4. Local Development & Testing

```bash
cd web
npm ci
cp .env.example .env.local   # fill PAXINI_HF_WRITE_TOKEN for local upload tests

npm run typecheck            # TypeScript strict check
npm test                     # Vitest: RRD interop (Python rerun verify), Worker Mode, protocol, capture, archive, IndexedDB, upload API
npm run build                # Production Next.js build (no rustc required)
npm run dev                  # Local dev server at http://localhost:3000
```

### Real-browser smoke test (production build, never uploads)

`e2e/smoke.cjs` drives headless Chromium (WebGL 2 via SwiftShader, so Rerun really renders) against `next start`, with a fake GEN4 board on `navigator.serial` (`e2e/fakeSerial.cjs`), `/api/*` fulfilled in the browser, and every non-localhost request aborted. It checks that both WASM assets return 200, that the Rerun `<canvas>` renders non-blank pixels, the 91 Hz indicator, calibration / labels / recording / simulated pinch through real in-Rerun tile clicks (`selection_change`), a mocked upload with no secret header, Demo Mode isolation, and EN / id-ID / ZH / BM switching, with zero console or page errors. Playwright is used from a global install (`npm i -g playwright && npx playwright install chromium`).

```bash
npm run build
npm run e2e:smoke   # spawns `next start` on a free port; screenshots -> /tmp/paxini-rerun-web-screenshots
```

To rebuild the Rust WASM RRD encoder from source (requires Rust `wasm32-unknown-unknown` target + `wasm-bindgen` 0.2.131):

```bash
cd web
npm run build:rrd-wasm
```
