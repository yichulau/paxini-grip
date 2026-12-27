// Optional browser smoke test for the worker collector UI.
//
// Drives a real Chromium against a running `next start` with:
//   - a fake GEN4 High-Speed board on navigator.serial (e2e/fakeSerial.cjs), and
//   - every /api/* request mocked in the browser; all non-localhost traffic aborted.
// It NEVER talks to Hugging Face. Usage (Playwright installed globally, not a dependency):
//   npm run build && npx next start -p 3311 &
//   NODE_PATH="$(npm root -g)" node e2e/smoke.cjs http://localhost:3311 [shotsDir]
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");
const { unzipSync, strFromU8 } = require("fflate");

const BASE = process.argv[2] || "http://localhost:3311";
const DIR = __dirname;
const SHOTS = process.argv[3] || path.join(DIR, "shots");
fs.mkdirSync(SHOTS, { recursive: true });
const fakeSerial = fs.readFileSync(path.join(DIR, "fakeSerial.cjs"), "utf8");

const results = [];
function check(name, cond, extra = "") {
  results.push({ name, ok: Boolean(cond), extra });
  console.log(`${cond ? "PASS" : "FAIL"} ${name}${extra ? " :: " + extra : ""}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const browser = await chromium.launch();
  const uploads = [];
  let uploadMode = "ok";
  const externalRequests = [];

  async function setupContext(opts = {}) {
    const ctx = await browser.newContext({ viewport: { width: 1366, height: 900 }, ...opts });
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
        const body = req.postDataBuffer();
        uploads.push({ mode: uploadMode, headers: h, body });
        if (uploadMode === "unauthorized") {
          return route.fulfill({ status: 401, contentType: "application/json", body: JSON.stringify({ ok: false, code: "unauthorized", error: "Invalid or missing upload access secret." }) });
        }
        return route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ ok: true, uploaded: true, deduplicated: false, repoId: "YiChuLau/paxini-paper-bag-tactile-91hz", remotePath: `shifts/2026-12-27/${h["x-paxini-shift-id"]}.zip`, zipSha256: h["x-paxini-zip-sha256"], episodeCount: 1 }),
        });
      }
      return route.continue();
    });
    return ctx;
  }

  // ---------------- 1. Unsupported browser ----------------
  {
    const ctx = await setupContext();
    await ctx.addInitScript(() => {
      Object.defineProperty(Navigator.prototype, "serial", { get: () => undefined, configurable: true });
    });
    const page = await ctx.newPage();
    await page.goto(BASE);
    await page.getByText("This browser cannot connect to the glove").waitFor({ timeout: 10000 });
    check("unsupported browser message shown", await page.getByText("Google Chrome or Microsoft Edge").first().isVisible());
    check("connect button disabled when unsupported", await page.getByRole("button", { name: "Connect Glove (USB-C)" }).isDisabled());
    check("demo still available when unsupported", await page.getByRole("button", { name: "Demo Mode (No Upload)" }).isEnabled());
    await page.screenshot({ path: path.join(SHOTS, "01_unsupported_browser.png"), fullPage: true });
    await ctx.close();
  }

  // ---------------- 2. Real (fake serial) flow ----------------
  const ctx = await setupContext();
  await ctx.addInitScript(fakeSerial);
  let page = await ctx.newPage();
  const dialogs = [];
  page.on("dialog", async (d) => { dialogs.push(d.type()); await d.accept(); });
  await page.goto(BASE);
  await page.getByRole("heading", { name: "Paxini Grip · Worker Mode" }).waitFor();
  await page.screenshot({ path: path.join(SHOTS, "02_initial.png"), fullPage: true });
  check("start recording disabled before setup", await page.getByRole("button", { name: "Start recording" }).isDisabled());

  await page.getByRole("button", { name: "Connect Glove (USB-C)" }).click();
  await page.getByText("2 fingertips (Thumb-Tip, Index-Tip) · firmware ADAPTER_FW02.40").waitFor({ timeout: 10000 });
  check("glove connected via Web Serial", true);
  await sleep(1500);
  const hzText = await page.getByLabel("Data rate").textContent();
  check("live data rate ~91 Hz", parseInt(hzText, 10) > 50, hzText);

  // Calibration refused under load
  await page.evaluate(() => window.__glove.setForce(3));
  await sleep(200);
  await page.getByRole("button", { name: "Calibrate (hand open)" }).click();
  await sleep(300);
  check("calibration refused under load", await page.getByText("Recalibration refused").first().isVisible());
  await page.evaluate(() => window.__glove.setForce(0));
  await sleep(300);
  await page.getByRole("button", { name: "Calibrate (hand open)" }).click();
  await page.getByText("Calibration complete.").waitFor({ timeout: 5000 });
  check("calibration completes in free air", true);

  // Labels
  await page.getByLabel("Freshness", { exact: true }).check();
  await page.getByLabel("Verified Freshness").selectOption("verified_fresh");
  await page.getByLabel("Product Identity (SKU)").selectOption("baguette");
  await page.getByLabel("Batch ID").fill("B20261227-01");
  await page.getByLabel("Operator ID (pseudonymized)").fill("alice@bakery.com");
  check("email operator id rejected", await page.getByText("not your name or email").first().isVisible());
  await page.getByLabel("Operator ID (pseudonymized)").fill("worker_07");
  check("start enabled after setup", await page.getByRole("button", { name: "Start recording" }).isEnabled());
  await page.getByRole("button", { name: "Start recording" }).click();
  await page.getByText("Please gently pinch the bread.").first().waitFor();

  // Accepted pinch #1 (screenshot mid-pinch)
  await page.evaluate(() => window.__glove.pinch(2.6, 1.2));
  await sleep(550);
  await page.screenshot({ path: path.join(SHOTS, "03_mid_pinch_live.png"), fullPage: true });
  await page.getByText("Sample recorded successfully.").waitFor({ timeout: 5000 });
  check("pinch 1 accepted & saved", await page.getByText("B20261227-01-S0001").first().isVisible());

  // Rejected (too light)
  await sleep(500);
  await page.evaluate(() => window.__glove.pinch(0.42, 1.0));
  await page.getByText("Sample rejected.").waitFor({ timeout: 5000 });
  check("light pinch rejected with reason", true, await page.locator(".result-bad").textContent());

  // Accepted pinch #2
  await sleep(500);
  await page.evaluate(() => window.__glove.pinch(3.0, 1.1));
  await page.getByText("B20261227-01-S0002").first().waitFor({ timeout: 5000 });
  check("pinch 2 accepted with next specimen id", true);

  // Label change pauses recording
  await page.getByLabel("Verified Freshness").selectOption("verified_stale");
  check("label change pauses recording", await page.getByText("Labels changed, so recording was paused").isVisible());
  await page.getByLabel("Verified Freshness").selectOption("verified_fresh");
  await page.getByRole("button", { name: "Start recording" }).click();

  // Undo last
  await page.getByRole("button", { name: "Undo" }).click();
  await page.getByText("Last sample undone. Specimen B20261227-01-S0002").waitFor();
  check("undo marks last sample undone and re-uses specimen id", (await page.locator(".recording-as").textContent()).includes("B20261227-01-S0002"));
  await page.getByRole("button", { name: "Start recording" }).isVisible();

  // USB unplug mid-pinch
  await page.evaluate(() => window.__glove.pinch(2.5, 2.0));
  await sleep(400);
  await page.evaluate(() => window.__glove.unplug());
  await page.getByText("Glove disconnected. Plug the USB cable back in").first().waitFor({ timeout: 5000 });
  check("unplug detected; interrupted pinch discarded", await page.getByText("The pinch in progress was discarded").isVisible());
  await page.screenshot({ path: path.join(SHOTS, "04_usb_unplugged.png"), fullPage: true });
  await sleep(2100); // let the interrupted fake pinch envelope finish
  await page.evaluate(() => window.__glove.replug());
  await page.getByText("2 fingertips (Thumb-Tip, Index-Tip)").waitFor({ timeout: 8000 });
  check("auto-reconnect after replug", true);
  check("recalibration required after reconnect", await page.getByRole("button", { name: "Start recording" }).isDisabled());
  await page.getByRole("button", { name: "Calibrate (hand open)" }).click();
  await page.getByText("Calibration complete.").waitFor({ timeout: 5000 });
  await page.getByRole("button", { name: "Start recording" }).click();
  await page.evaluate(() => window.__glove.pinch(2.4, 1.0));
  await page.getByText("B20261227-01-S0002").first().waitFor({ timeout: 5000 });
  await sleep(1500);
  const rows1 = await page.locator("table.pending tbody tr").count();
  check("pending list shows 3 stored (2 waiting + 1 undone)", rows1 === 3, String(rows1));

  // Reload: leave warning + recovery from IndexedDB
  await page.getByRole("button", { name: "Pause" }).click();
  const closed = page.close({ runBeforeUnload: true });
  await sleep(800);
  await closed;
  check("leave-page warning fires with unsent data", dialogs.includes("beforeunload"), dialogs.join(","));
  page = await ctx.newPage();
  page.on("dialog", async (d) => { await d.accept(); });
  await page.goto(BASE);
  await page.getByText("3 unsent recording(s) from an earlier session").waitFor({ timeout: 8000 });
  check("unsent recordings restored after reload", true);

  // Upload: HF token guard, public ack, 401, then success
  await page.getByLabel("Upload Access Secret").fill("hf_abcdefghijklmnopqrstuv");
  check("HF token rejected in secret field", await page.getByText("This looks like a Hugging Face").first().isVisible());
  await page.getByLabel("Upload Access Secret").fill("wrong-secret-0000");
  check("upload blocked until public ack", await page.getByRole("button", { name: "Upload now" }).isDisabled());
  await page.getByLabel("I understand that uploaded recordings are public.").check();
  uploadMode = "unauthorized";
  await page.getByRole("button", { name: "Upload now" }).click();
  await page.getByText("The upload access secret was rejected").waitFor({ timeout: 8000 });
  const rows2 = await page.locator("table.pending tbody tr").count();
  check("401 keeps all recordings locally", rows2 === 3, String(rows2));
  await page.screenshot({ path: path.join(SHOTS, "05_upload_rejected_secret.png"), fullPage: true });
  uploadMode = "ok";
  await page.getByLabel("Upload Access Secret").fill("correct-secret-1234");
  await page.getByRole("button", { name: "Upload now" }).click();
  await page.getByText("No recordings waiting.").waitFor({ timeout: 8000 });
  check("successful upload clears local queue", true);
  const okUploads = uploads.filter((u) => u.mode === "ok");
  check("exactly one mocked upload request", okUploads.length === 1, String(okUploads.length));
  if (okUploads[0]) {
    const u = okUploads[0];
    check("upload uses Bearer access secret (not HF token)", u.headers.authorization === "Bearer correct-secret-1234");
    const files = unzipSync(new Uint8Array(u.body));
    const meta = JSON.parse(strFromU8(files["shift_meta.json"]));
    check("shift_meta worker_id pseudonymized", /^op_[0-9a-f]{16}$/.test(meta.worker_id), meta.worker_id);
    check("archive has 3 episodes (incl. undone audit record)", meta.episode_count === 3, String(meta.episode_count));
    const metas = Object.keys(files).filter((k) => k.includes("/episodes/") && k.endsWith("_meta.json")).map((k) => JSON.parse(strFromU8(files[k])));
    const prov = new Set(metas.map((m) => m.provenance && m.provenance.source_provenance));
    check("all episodes original_physical", prov.size === 1 && prov.has("original_physical"), [...prov].join(","));
    const labels = metas.map((m) => `${m.physical_specimen_id}:${m.freshness}:${m.product_identity}:${m.ground_truth_status ?? ""}`);
    check("episode labels & specimen ids correct", labels.filter((l) => l.includes("verified_fresh:baguette")).length === 3, labels.join(" | "));
    check("undone episode excluded from training", metas.some((m) => m.ground_truth_status === "undone" && m.excluded_from_training === true));
    check("raw operator id not in archive", !Buffer.from(u.body).includes("worker_07"));
  }
  await page.screenshot({ path: path.join(SHOTS, "06_uploaded.png"), fullPage: true });

  // Auto-upload after a new recording
  await page.getByRole("button", { name: "Connect Glove (USB-C)" }).click();
  await page.getByText("2 fingertips (Thumb-Tip, Index-Tip)").waitFor({ timeout: 8000 });
  await sleep(300);
  await page.getByRole("button", { name: "Calibrate (hand open)" }).click();
  await page.getByText("Calibration complete.").waitFor({ timeout: 5000 });
  await page.getByLabel("Verified Freshness").selectOption("verified_stale");
  await page.getByLabel("Product Identity (SKU)").selectOption("baguette");
  check("batch & operator remembered after reload", (await page.getByLabel("Batch ID").inputValue()) === "B20261227-01");
  check("specimen numbering resumes after upload+reload", (await page.locator(".recording-as").textContent()).includes("S0003"), await page.locator(".recording-as").textContent());
  await page.getByRole("button", { name: "Start recording" }).click();
  await page.evaluate(() => window.__glove.pinch(4.0, 1.0));
  await page.locator(".result-ok").getByText("B20261227-01-S0003").waitFor({ timeout: 5000 });
  check("new recording waiting before auto-upload", await page.getByText("1 recording(s) waiting on this computer.").isVisible());
  await page.getByText("No recordings waiting.").first().waitFor({ timeout: 30000 });
  check("auto-upload sent the new recording", uploads.filter((u) => u.mode === "ok").length === 2);

  // Language switch
  await page.getByRole("button", { name: "Bahasa Indonesia" }).click();
  check("html lang updated to id-ID", (await page.evaluate(() => document.documentElement.lang)) === "id-ID");
  await page.screenshot({ path: path.join(SHOTS, "07_bahasa_indonesia.png"), fullPage: true });
  await page.getByRole("button", { name: "中文" }).click();
  await page.screenshot({ path: path.join(SHOTS, "08_chinese.png"), fullPage: false });
  await page.getByRole("button", { name: "English" }).click();

  // ---------------- 3. Demo mode ----------------
  await page.getByRole("button", { name: "Disconnect" }).click();
  const uploadsBeforeDemo = uploads.length;
  await page.getByRole("button", { name: "Demo Mode (No Upload)" }).click();
  await page.getByText("DEMO MODE").first().waitFor();
  check("demo hides upload & says never uploaded", await page.getByText("Demo mode: recordings stay in this browser and can never be uploaded.").isVisible());
  await sleep(300);
  await page.getByRole("button", { name: "Calibrate (hand open)" }).click();
  await page.getByText("Calibration complete.").waitFor({ timeout: 5000 });
  await page.getByLabel("Verified Freshness").selectOption("verified_fresh");
  await page.getByLabel("Product Identity (SKU)").selectOption("croissant");
  await page.getByRole("button", { name: "Start recording" }).click();
  await page.getByRole("button", { name: "Simulate soft pinch" }).click();
  await page.getByText("Sample recorded successfully.").waitFor({ timeout: 6000 });
  await sleep(22000); // longer than the auto-upload delay
  check("demo recording stored as demo-only", await page.getByText("Demo only, never uploaded").first().isVisible());
  check("no upload requests in demo mode", uploads.length === uploadsBeforeDemo, `${uploads.length} vs ${uploadsBeforeDemo}`);
  await page.screenshot({ path: path.join(SHOTS, "09_demo_mode.png"), fullPage: true });
  await page.getByRole("button", { name: "Exit demo" }).click();
  check("real queue unaffected by demo", await page.getByText("No recordings waiting.").isVisible());
  check("demo labels cleared when returning to real mode", (await page.getByLabel("Product Identity (SKU)").inputValue()) === "");

  // Narrow laptop width
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.screenshot({ path: path.join(SHOTS, "10_narrow_1024.png"), fullPage: true });

  check("no external network requests", externalRequests.length === 0, externalRequests.join(","));
  await browser.close();
  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
})().catch((e) => {
  console.error("SMOKE ERROR", e);
  process.exit(2);
});
