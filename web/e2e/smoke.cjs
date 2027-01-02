// Real-browser smoke test for the full-screen Rerun Worker Mode collector (production build).
//
// Drives a real headless Chromium (WebGL 2 via SwiftShader, so @rerun-io/web-viewer actually
// renders) against `next start` with:
//   - a fake GEN4 High-Speed board on navigator.serial (e2e/fakeSerial.cjs),
//   - /api/health and /api/upload fulfilled in the browser (never reaches the Next server or HF),
//   - every non-localhost request aborted (and counted as a failure).
// It NEVER talks to Hugging Face.
//
// Usage (Playwright is used from a global install; it is not a project dependency):
//   npm run build
//   npm run e2e:smoke                         # spawns `next start` on a free port itself
//   node e2e/smoke.cjs http://localhost:3311  # or reuse an already running production server
// Screenshots go to $PAXINI_E2E_SHOTS or /tmp/paxini-rerun-web-screenshots (never committed).
const path = require("path");
const fs = require("fs");
const net = require("net");
const { spawn, execSync } = require("child_process");
const { unzipSync, strFromU8 } = require("fflate");

function loadPlaywright() {
  try {
    return require("playwright");
  } catch {
    const globalRoot = execSync("npm root -g").toString().trim();
    return require(path.join(globalRoot, "playwright"));
  }
}
const { chromium } = loadPlaywright();

const WEB_DIR = path.resolve(__dirname, "..");
const SHOTS = process.env.PAXINI_E2E_SHOTS || "/tmp/paxini-rerun-web-screenshots";
const VIEWPORT = { width: 1440, height: 900 };
const fakeSerial = fs.readFileSync(path.join(__dirname, "fakeSerial.cjs"), "utf8");
fs.mkdirSync(SHOTS, { recursive: true });

const results = [];
function check(name, cond, extra = "") {
  results.push({ name, ok: Boolean(cond), extra });
  console.log(`${cond ? "PASS" : "FAIL"} ${name}${extra !== "" ? " :: " + extra : ""}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

async function startProductionServer() {
  if (!fs.existsSync(path.join(WEB_DIR, ".next", "BUILD_ID"))) {
    throw new Error("No production build found: run `npm run build` first.");
  }
  const port = await freePort();
  const nextBin = require.resolve("next/dist/bin/next", { paths: [WEB_DIR] });
  const child = spawn(process.execPath, [nextBin, "start", "-p", String(port)], {
    cwd: WEB_DIR,
    env: { ...process.env, PAXINI_HF_WRITE_TOKEN: "" }, // upload API must be unusable server-side
    stdio: ["ignore", "pipe", "pipe"],
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 120; i++) {
    try {
      const res = await fetch(base + "/");
      if (res.ok) return { base, stop: () => child.kill("SIGTERM") };
    } catch {
      // not listening yet
    }
    await sleep(250);
  }
  child.kill("SIGTERM");
  throw new Error("next start did not become ready");
}

(async () => {
  const server = process.argv[2]
    ? { base: process.argv[2].replace(/\/$/, ""), stop: () => undefined }
    : await startProductionServer();
  const BASE = server.base;
  console.log(`Target: ${BASE} (production build) · screenshots: ${SHOTS}`);

  const browser = await chromium.launch({
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
  });

  // Separate blank page decodes PNG screenshots for pixel statistics (no image deps needed).
  const analyzer = await (await browser.newContext()).newPage();
  async function pixelStats(png, prevPng) {
    return analyzer.evaluate(
      async ([b64, prevB64]) => {
        async function load(src) {
          const img = new Image();
          img.src = "data:image/png;base64," + src;
          await img.decode();
          const c = document.createElement("canvas");
          c.width = img.width;
          c.height = img.height;
          const ctx = c.getContext("2d", { willReadFrequently: true });
          ctx.drawImage(img, 0, 0);
          return ctx.getImageData(0, 0, c.width, c.height);
        }
        const cur = await load(b64);
        const d = cur.data;
        const counts = new Map();
        for (let i = 0; i < d.length; i += 4) {
          const k = ((d[i] >> 3) << 10) | ((d[i + 1] >> 3) << 5) | (d[i + 2] >> 3);
          counts.set(k, (counts.get(k) || 0) + 1);
        }
        const total = d.length / 4;
        let dominant = 0;
        for (const v of counts.values()) dominant = Math.max(dominant, v);
        let changed = null;
        if (prevB64) {
          const prev = (await load(prevB64)).data;
          let n = 0;
          for (let i = 0; i < d.length; i += 4) {
            if (Math.abs(d[i] - prev[i]) + Math.abs(d[i + 1] - prev[i + 1]) + Math.abs(d[i + 2] - prev[i + 2]) > 24) n++;
          }
          changed = n / total;
        }
        return {
          width: cur.width,
          height: cur.height,
          distinctColors: counts.size,
          nonDominantFraction: 1 - dominant / total,
          changedFraction: changed,
        };
      },
      [png.toString("base64"), prevPng ? prevPng.toString("base64") : null],
    );
  }

  const ctx = await browser.newContext({ viewport: VIEWPORT, deviceScaleFactor: 1 });
  const uploads = [];
  const externalRequests = [];
  await ctx.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.hostname !== "localhost" && url.hostname !== "127.0.0.1") {
      externalRequests.push(url.href);
      return route.abort();
    }
    if (url.pathname === "/api/health") {
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ ok: true, configured: true, datasetRepo: "YiChuLau/paxini-paper-bag-tactile-91hz", maxUploadBytes: 4194304 }),
      });
    }
    if (url.pathname === "/api/upload") {
      const req = route.request();
      const h = req.headers();
      uploads.push({ headers: h, body: req.postDataBuffer() });
      return route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          ok: true,
          uploaded: true,
          deduplicated: false,
          repoId: "YiChuLau/paxini-paper-bag-tactile-91hz",
          remotePath: `shifts/2026-12-28/${h["x-paxini-shift-id"]}.zip`,
          zipSha256: h["x-paxini-zip-sha256"],
          episodeCount: 1,
        }),
      });
    }
    return route.continue();
  });
  await ctx.addInitScript(fakeSerial);

  const page = await ctx.newPage();
  const consoleErrors = [];
  const pageErrors = [];
  const wasm = [];
  page.on("console", (m) => {
    if (m.type() === "error") consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) => pageErrors.push(e.message));
  page.on("response", (r) => {
    if (new URL(r.url()).pathname.endsWith(".wasm")) wasm.push({ path: new URL(r.url()).pathname, status: r.status() });
  });

  const app = page.locator(".rerun-app");
  const host = page.getByTestId("rerun-viewer-host");
  const attr = (name, value, timeout = 10000) =>
    page.waitForFunction(
      ([n, v]) => document.querySelector(".rerun-app")?.getAttribute(n) === v,
      [name, String(value)],
      { timeout },
    );

  // Rerun Worker Mode blueprint: [banner | HUD+tactile | control tiles | language tiles].
  // Tiles are equal-width columns; rows sit at fixed fractions of the views area
  // (below Rerun's 36 px top panel, above its 28 px collapsed time panel).
  async function clickTile(row, index, count) {
    const box = await host.boundingBox();
    const viewsTop = box.y + 36;
    const viewsH = box.height - 36 - 28;
    const y = viewsTop + (row === "controls" ? 0.852 : 0.955) * viewsH;
    const x = box.x + ((index + 0.5) * box.width) / count;
    await page.mouse.click(x, y);
    await page.mouse.move(VIEWPORT.width - 4, 12); // park the cursor so tooltips never cover screenshots
  }
  const LANG = { id: 0, en: 1, zh: 2, ms: 3 };
  const realTiles = { calibrate: 0, record: 1, undo: 2, task: 3, condition: 4, product: 5, n: 6 };
  const demoTiles = { ...realTiles, sim_soft: 6, sim_firm: 7, n: 8 };

  // ---------------- 1. Initial full-screen Rerun viewer ----------------
  const t0 = Date.now();
  await page.goto(BASE);
  await attr("data-rerun-status", "ready", 60000);
  const canvas = page.locator("[data-testid=rerun-viewer-host] canvas").first();
  await canvas.waitFor({ state: "visible", timeout: 30000 });
  await sleep(2500); // let Rerun ingest the blueprint, banner and tiles
  check("Rerun WebViewer ready", true, `${Date.now() - t0} ms`);

  const reViewer = wasm.find((w) => /\/_next\/static\/media\/re_viewer_bg\.[0-9a-f]+\.wasm$/.test(w.path));
  const encoder = wasm.find((w) => w.path === "/rerun/rrd_encoder_bg.wasm");
  check("re_viewer_bg.<hash>.wasm loaded with HTTP 200", reViewer && reViewer.status === 200, reViewer ? `${reViewer.path} ${reViewer.status}` : "missing");
  check("/rerun/rrd_encoder_bg.wasm loaded with HTTP 200", encoder && encoder.status === 200, encoder ? `${encoder.status}` : "missing");

  const gpu = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const ext = gl && gl.getExtension("WEBGL_debug_renderer_info");
    return gl ? (ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "webgl2") : "none";
  });
  console.log(`  graphics: ${gpu}`);

  const canvasBox = await canvas.boundingBox();
  const hostBox = await host.boundingBox();
  check(
    "Rerun <canvas> fills the stage below the top bar",
    canvasBox && canvasBox.width >= VIEWPORT.width - 2 && canvasBox.height >= VIEWPORT.height - 60 && Math.abs(canvasBox.y - hostBox.y) < 2,
    canvasBox ? `${Math.round(canvasBox.x)},${Math.round(canvasBox.y)} ${Math.round(canvasBox.width)}x${Math.round(canvasBox.height)}` : "none",
  );
  const allCanvases = await page.locator("canvas").count();
  const rerunCanvases = await page.locator("[data-testid=rerun-viewer-host] canvas").count();
  check("no custom canvas outside the Rerun viewer", allCanvases === rerunCanvases && rerunCanvases >= 1, `${rerunCanvases}/${allCanvases}`);

  const initialPng = await page.screenshot({ clip: canvasBox });
  const initialStats = await pixelStats(initialPng);
  check(
    "Rerun canvas renders non-blank pixels",
    initialStats.distinctColors > 40 && initialStats.nonDominantFraction > 0.15,
    `${initialStats.width}x${initialStats.height}, ${initialStats.distinctColors} colours, ${(100 * initialStats.nonDominantFraction).toFixed(1)}% non-background`,
  );

  // Minimal chrome only: Web Serial connect, Demo toggle, Batch/Operator inputs, Upload/Backup
  const headerButtons = await page.locator("header.rerun-topbar button").allTextContents();
  // App-owned fields only (Rerun/egui keeps an invisible 1x1 IME text agent inside its host)
  const inputs = await page.evaluate(
    () => [...document.querySelectorAll("input, select, textarea")].filter((el) => !el.closest("[data-testid=rerun-viewer-host]")).length,
  );
  check("top bar has Connect Glove + Demo + Upload only", JSON.stringify(headerButtons) === JSON.stringify(["Connect Glove (USB-C)", "Demo Mode (No Upload)", "Upload now (0)"]), JSON.stringify(headerButtons));
  check("only Batch + Operator inputs (no secret/password field)", inputs === 2 && (await page.locator("input[type=password]").count()) === 0, String(inputs));
  const bodyText = await page.locator("body").innerText();
  check("no upload secret / wizard UI", !/secret|password|step \d|langkah|步骤/i.test(bodyText) && (await page.locator("h1, h2, h3, table, form").count()) === 0);
  check("html lang starts as en", (await page.evaluate(() => document.documentElement.lang)) === "en");
  await page.screenshot({ path: path.join(SHOTS, "01-initial-rerun.png") });

  // ---------------- 2. Fake GEN4 glove over Web Serial + mocked upload ----------------
  await page.getByRole("button", { name: "Connect Glove (USB-C)" }).click();
  await page.locator(".pill-ok").waitFor({ timeout: 10000 });
  await sleep(2000);
  const hzReal = parseInt(await page.locator(".pill-ok").textContent(), 10);
  check("Web Serial glove streams ~91 Hz (Hz indicator)", hzReal >= 60 && hzReal <= 130, `${hzReal} Hz`);
  check("top bar swaps Connect for Disconnect", await page.getByRole("button", { name: "Disconnect" }).isVisible());

  await clickTile("controls", realTiles.calibrate, realTiles.n);
  await attr("data-calibration", "ready", 10000);
  check("in-Rerun Calibrate tile click calibrates (selection_change)", true);
  await page.getByLabel("Batch ID").fill("B20261228-01");
  await page.getByLabel("Operator ID (pseudonymized)").fill("worker_07");
  await clickTile("controls", realTiles.condition, realTiles.n);
  await sleep(400);
  await clickTile("controls", realTiles.product, realTiles.n);
  await attr("data-labels-ok", "1", 6000);
  check("in-Rerun Condition + Product tiles set ground-truth labels", true);
  await clickTile("controls", realTiles.record, realTiles.n);
  await attr("data-recording", "armed", 6000);
  check("in-Rerun Start recording tile arms capture", true);

  await page.evaluate(() => window.__glove.pinch(2.6, 1.2));
  await attr("data-accepted", "1", 8000);
  check("fake-glove pinch captured and accepted", true);
  await page.getByRole("button", { name: "Upload now (1)" }).waitFor({ timeout: 5000 });
  await page.getByRole("button", { name: "Upload now (1)" }).click();
  await page.getByRole("button", { name: "Upload now (0)" }).waitFor({ timeout: 10000 });
  check("exactly one (mocked) upload request", uploads.length === 1, String(uploads.length));
  if (uploads[0]) {
    const u = uploads[0];
    check("upload sends no Authorization / secret header", !u.headers.authorization && !Object.keys(u.headers).some((k) => /secret/i.test(k)));
    check("upload carries shift + sha256 headers", /^[0-9a-f]{64}$/.test(u.headers["x-paxini-zip-sha256"] || "") && Boolean(u.headers["x-paxini-shift-id"]));
    const files = unzipSync(new Uint8Array(u.body));
    const meta = JSON.parse(strFromU8(files["shift_meta.json"]));
    check("shift archive: 1 episode, pseudonymized worker", meta.episode_count === 1 && /^op_[0-9a-f]{16}$/.test(meta.worker_id), `${meta.episode_count} · ${meta.worker_id}`);
    check("raw operator id not in archive", !Buffer.from(u.body).includes("worker_07"));
  }
  await page.getByRole("button", { name: "Disconnect" }).click();
  await page.getByRole("button", { name: "Connect Glove (USB-C)" }).waitFor();

  // ---------------- 3. Demo Mode: live tactile + simulated pinch in Rerun ----------------
  const uploadsBeforeDemo = uploads.length;
  await page.getByRole("button", { name: "Demo Mode (No Upload)" }).click();
  await attr("data-mode", "demo");
  await page.locator(".pill-ok").waitFor({ timeout: 10000 });
  await sleep(2000);
  const hzDemo = parseInt(await page.locator(".pill-ok").textContent(), 10);
  check("Demo stream updates Hz indicator", hzDemo >= 60 && hzDemo <= 130, `${hzDemo} Hz`);
  check("Demo hides upload, shows demo counter", (await page.getByRole("button", { name: /Upload now/ }).count()) === 0 && (await page.getByText("0 demo recording(s)").isVisible()));

  await clickTile("controls", demoTiles.calibrate, demoTiles.n);
  await attr("data-calibration", "ready", 10000);
  await clickTile("controls", demoTiles.condition, demoTiles.n);
  await sleep(400);
  await clickTile("controls", demoTiles.product, demoTiles.n);
  await attr("data-labels-ok", "1", 6000);
  await clickTile("controls", demoTiles.record, demoTiles.n);
  await attr("data-recording", "armed", 6000);
  check("Demo: calibrate, labels and start via Rerun tiles", true);

  const beforePinch = await page.screenshot({ clip: canvasBox });
  await clickTile("controls", demoTiles.sim_firm, demoTiles.n);
  await sleep(480); // ~peak of the 1.1 s simulated envelope: taxels lit + normal-force arrows
  const midPinch = await page.screenshot({ clip: canvasBox });
  await page.screenshot({ path: path.join(SHOTS, "02-demo-live-tactile.png") });
  const liveStats = await pixelStats(midPinch, beforePinch);
  check(
    "live tactile frames change Rerun pixels during simulated pinch",
    liveStats.changedFraction > 0.01 && liveStats.distinctColors > 40,
    `${(100 * liveStats.changedFraction).toFixed(1)}% pixels changed, ${liveStats.distinctColors} colours`,
  );
  await attr("data-accepted", "1", 10000);
  await page.getByText("1 demo recording(s)").waitFor({ timeout: 5000 });
  check("Demo simulated pinch captured (stored demo-only)", true);
  check("no upload request in Demo Mode", uploads.length === uploadsBeforeDemo);

  // ---------------- 4. Language switching via in-Rerun language tiles ----------------
  const langs = [
    ["id", "id-ID", "Keluar demo"],
    ["ms", "ms-MY", "Keluar demo"],
    ["en", "en", "Exit demo"],
    ["zh", "zh-CN", "退出演示"],
  ];
  for (const [code, bcp47, exitLabel] of langs) {
    await clickTile("languages", LANG[code], 4);
    await page.waitForFunction((l) => document.documentElement.lang === l, bcp47, { timeout: 6000 });
    await page.getByRole("button", { name: exitLabel }).waitFor({ timeout: 3000 });
    check(`language tile → ${bcp47} (html lang + top bar)`, true);
    await sleep(500);
  }
  await sleep(1500);
  const zhPng = await page.screenshot({ clip: canvasBox });
  const zhStats = await pixelStats(zhPng, midPinch);
  check("Rerun HUD repaints after language switch", zhStats.changedFraction > 0.01, `${(100 * zhStats.changedFraction).toFixed(1)}% pixels changed`);
  await page.screenshot({ path: path.join(SHOTS, "03-recording-and-i18n.png") });

  // Keyboard shortcut parity (1 = Bahasa Indonesia, L cycles) still works with focus on the page
  await page.locator(".topbar-brand").click();
  await page.keyboard.press("2");
  await page.waitForFunction(() => document.documentElement.lang === "en", null, { timeout: 4000 });
  check("keyboard shortcut 2 → English", true);

  // ---------------- Global invariants ----------------
  check("zero uncaught page errors", pageErrors.length === 0, pageErrors.join(" | "));
  check("zero console errors", consoleErrors.length === 0, consoleErrors.join(" | "));
  check("zero external (non-localhost) requests", externalRequests.length === 0, externalRequests.join(","));

  await browser.close();
  server.stop();
  for (const f of ["01-initial-rerun.png", "02-demo-live-tactile.png", "03-recording-and-i18n.png"]) {
    const p = path.join(SHOTS, f);
    console.log(`  screenshot ${p} (${fs.statSync(p).size} bytes)`);
  }
  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
})().catch((e) => {
  console.error("SMOKE ERROR", e);
  process.exit(2);
});
