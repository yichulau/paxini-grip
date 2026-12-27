import "fake-indexeddb/auto";
import { strFromU8, unzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_MAX_SHIFT_ARCHIVE_BYTES,
  buildEpisodeBundle,
  chunkEpisodesIntoShiftArchives,
} from "@/lib/archive";
import {
  DEFAULT_MAX_CAPTURE_FRAMES,
  SafeCalibrationManager,
  SixPhasePinchCapture,
  segmentSixPhases,
  type CapturedPinch,
} from "@/lib/capture";
import {
  describeConnectError,
  detectBrowserSupport,
  gloveUnsupportedReasonKey,
  labelSignature,
  looksLikeForeignToken,
  nextSpecimenIndex,
  specimenIdFor,
  toPendingRow,
  uploadFailureKey,
  validateLabelForm,
  type LabelForm,
} from "@/lib/collector";
import type { ForceTriple, HardwareFrameSample, TaxelLsbTriple } from "@/lib/protocol";
import { DEMO_EPISODE_DB_NAME, PersistentEpisodeBuffer, REAL_EPISODE_DB_NAME } from "@/lib/storage";
import {
  EPISODE_ARCHIVE_OVERHEAD_BYTES,
  UploadHttpError,
  buildLocalBackupArchives,
  classifyUploadError,
  flushBufferedShiftsToServer,
} from "@/lib/upload";
import { makeSyntheticCapturedPinch } from "./fixtures";

const SECRET = "super-secret-access-token-1234";

function okFetch(calls: Array<{ headers: Record<string, string>; body: Uint8Array }>): typeof fetch {
  return async (_url, init) => {
    const headers = init?.headers as Record<string, string>;
    calls.push({ headers, body: new Uint8Array(init?.body as ArrayBuffer) });
    return new Response(
      JSON.stringify({
        ok: true,
        uploaded: true,
        deduplicated: false,
        repoId: "YiChuLau/paxini-paper-bag-tactile-91hz",
        remotePath: `shifts/2026-12-27/${headers["X-Paxini-Shift-Id"]}.zip`,
        zipSha256: headers["X-Paxini-Zip-Sha256"],
        episodeCount: 1,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
}

async function bundleFor(pinch: CapturedPinch, seq: number, operatorId = "worker_alice") {
  return buildEpisodeBundle({
    pinch,
    selection: {
      task: "freshness",
      freshness: "verified_fresh",
      productIdentity: "baguette",
      batchId: "B20261227-01",
      specimenId: specimenIdFor("B20261227-01", seq),
      operatorId,
      deviceId: "ADAPTER_FW02.40",
    },
    firmwareVersion: "ADAPTER_FW02.40",
    shiftId: "20261227_web_test",
    episodeSeq: seq,
    recordedAtUtc: `2026-12-27T10:00:${String(seq % 60).padStart(2, "0")}.000Z`,
  });
}

/** Incompressible worst case: 4 fingers x 85 taxels of pseudo-random int8 noise. */
function makeWorstCasePinch(tLen: number): CapturedPinch {
  const fingerNames = ["Thumb-Tip", "Index-Tip", "Middle-Tip", "Ring-Tip"];
  let seed = 0x1234567;
  const rnd = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed;
  };
  const timestampsS: number[] = [];
  const wrench: ForceTriple[][] = [];
  const taxels: TaxelLsbTriple[][][] = [];
  const metrics: [number, number, number][][] = [];
  for (let t = 0; t < tLen; t++) {
    timestampsS.push(Math.round((t / 91) * 1e6) / 1e6);
    const w: ForceTriple[] = [];
    const tx: TaxelLsbTriple[][] = [];
    const m: [number, number, number][] = [];
    for (let f = 0; f < fingerNames.length; f++) {
      w.push([((rnd() % 200) - 100) / 10, ((rnd() % 200) - 100) / 10, (rnd() % 250) / 10]);
      const pts: TaxelLsbTriple[] = [];
      for (let i = 0; i < 85; i++) pts.push([(rnd() % 256) - 128, (rnd() % 256) - 128, rnd() % 256]);
      tx.push(pts);
      m.push([(rnd() % 1000) / 7, (rnd() % 1000) / 3, (rnd() % 100) / 9]);
    }
    wrench.push(w);
    taxels.push(tx);
    metrics.push(m);
  }
  return {
    fingerNames,
    nTaxelsPerFinger: 85,
    timestampsS,
    rawWrenchN: wrench,
    calibratedWrenchN: wrench,
    rawTaxelsLsb: taxels,
    contactMetrics: metrics,
    segmentation: segmentSixPhases(timestampsS, wrench),
    quality: {
      accepted: true,
      rejectReasonKey: null,
      peakFzN: 5,
      durationS: timestampsS[tLen - 1],
      contactDurationS: 1,
      nFrames: tLen,
      activeFingers: 4,
      crackleDrops: 0,
      maxShearN: 1,
      maxAreaMm2: 50,
      maxPeakKpa: 100,
    },
    calibrationId: "cal_web_test",
    calibrationValid: true,
    sensorFaults: [],
    isMock: false,
    sourceProvenance: "original_physical",
    forcedTimeout: false,
  };
}

function frame(t: number, fz: number, fingers: string[]): HardwareFrameSample {
  const forcesN: Record<string, ForceTriple> = {};
  const distributedLsb: Record<string, TaxelLsbTriple[]> = {};
  for (const f of fingers) {
    forcesN[f] = [0, 0, fz];
    distributedLsb[f] = Array.from({ length: 85 }, (_, i) => [0, 0, fz > 0 && i < 20 ? 12 : 0]);
  }
  return {
    timestampS: t,
    forcesN,
    distributedLsb,
    errorCode: 0,
    faultedFingers: [],
    isMock: false,
    sourceProvenance: "original_physical",
  };
}

describe("Recording size bounds: a normal recording can never become unuploadable", () => {
  it("force-finalizes and rejects a pinch at the hard frame cap even if timestamps stall", () => {
    const fingers = ["Thumb-Tip", "Index-Tip"];
    const cal = new SafeCalibrationManager();
    const cap = new SixPhasePinchCapture({ fingerNames: fingers, maxCaptureFrames: 300 });
    let completed: CapturedPinch | null = null;
    for (let i = 0; i < 2000 && !completed; i++) {
      // Stuck clock: timestamp never advances, so the time-based 4.5 s limit cannot fire
      const res = cap.step(cal.apply(frame(1.0, 3.0, fingers)));
      completed = res.completedPinch;
    }
    expect(completed).not.toBeNull();
    expect(completed!.nTaxelsPerFinger).toBe(85);
    expect(completed!.timestampsS.length).toBeLessThanOrEqual(300);
    expect(completed!.quality.accepted).toBe(false);
    expect(completed!.quality.rejectReasonKey).toBe("quality_too_long");
  });

  it("packs a worst-case 4-finger incompressible pinch at the default frame cap under one upload part", async () => {
    const pinch = makeWorstCasePinch(DEFAULT_MAX_CAPTURE_FRAMES);
    const bundle = await bundleFor(pinch, 1);
    expect(bundle.npzBytes.byteLength + EPISODE_ARCHIVE_OVERHEAD_BYTES).toBeLessThan(DEFAULT_MAX_SHIFT_ARCHIVE_BYTES);
    const parts = await chunkEpisodesIntoShiftArchives({
      episodes: [bundle],
      shiftId: "20261227_worst",
      workerId: "op_test",
    });
    expect(parts.length).toBe(1);
    expect(parts[0].zipBytes.byteLength).toBeLessThanOrEqual(DEFAULT_MAX_SHIFT_ARCHIVE_BYTES);
  });

  it("holds back an oversized episode locally (never dropped) while uploading the rest, and backs it up", async () => {
    const buf = new PersistentEpisodeBuffer({ dbName: `paxini_test_oversize_${Date.now()}` });
    const small = await bundleFor(makeSyntheticCapturedPinch({ stiff: false, seed: 1 }), 1);
    const big = await bundleFor(makeWorstCasePinch(400), 2);
    await buf.saveEpisode(small);
    await buf.saveEpisode(big);

    const calls: Array<{ headers: Record<string, string>; body: Uint8Array }> = [];
    const cap = small.npzBytes.byteLength + EPISODE_ARCHIVE_OVERHEAD_BYTES + 20_000;
    expect(big.npzBytes.byteLength + EPISODE_ARCHIVE_OVERHEAD_BYTES).toBeGreaterThan(cap);

    const res = await flushBufferedShiftsToServer({
      buffer: buf,
      accessSecret: SECRET,
      workerId: "worker_alice",
      maxArchiveBytes: cap,
      fetchImpl: okFetch(calls),
    });
    expect(calls.length).toBe(1);
    expect(res.deletedEpisodeCount).toBe(1);
    expect(res.oversizedEpisodeIds).toEqual([big.episodeId]);
    expect(res.failures[0].kind).toBe("too_large");
    expect(uploadFailureKey(res.failures[0].kind)).toBe("web_upload_err_too_large");

    const left = await buf.listRealPending();
    expect(left.map((r) => r.episodeId)).toEqual([big.episodeId]);
    expect(left[0].lastError).toMatch(/upload part limit/);

    const backups = await buildLocalBackupArchives({ buffer: buf, workerId: "worker_alice" });
    expect(backups.length).toBe(1);
    expect(backups[0].episodeIds).toEqual([big.episodeId]);
    // Backup never removes anything from the queue
    expect((await buf.listRealPending()).length).toBe(1);
  });
});

describe("Upload client: privacy and actionable failures", () => {
  it("publishes only a pseudonymized worker_id in shift_meta (never the raw operator ID)", async () => {
    const buf = new PersistentEpisodeBuffer({ dbName: `paxini_test_pseudo_${Date.now()}` });
    await buf.saveEpisode(await bundleFor(makeSyntheticCapturedPinch({ stiff: true, seed: 3 }), 3));
    const calls: Array<{ headers: Record<string, string>; body: Uint8Array }> = [];
    await flushBufferedShiftsToServer({
      buffer: buf,
      accessSecret: SECRET,
      workerId: "alice.smith",
      fetchImpl: okFetch(calls),
    });
    expect(calls.length).toBe(1);
    const files = unzipSync(calls[0].body);
    const meta = JSON.parse(strFromU8(files["shift_meta.json"]));
    expect(meta.worker_id).toMatch(/^op_[0-9a-f]{16}$/);
    const raw = new TextDecoder().decode(calls[0].body);
    expect(raw).not.toContain("alice.smith");
    expect(calls[0].headers.Authorization).toBe(`Bearer ${SECRET}`);
  });

  it("classifies wrong secret / not configured / HF upstream / offline and stops early without losing data", async () => {
    expect(classifyUploadError(new UploadHttpError("bad", 401, "unauthorized")).kind).toBe("auth");
    // Only 401 + code "unauthorized" counts as a wrong worker access secret!
    expect(classifyUploadError(new UploadHttpError("hf rejected", 502, "hf_hub_error")).kind).toBe("hf_upstream");
    expect(classifyUploadError(new UploadHttpError("hf 401", 401, "hf_hub_error")).kind).toBe("hf_upstream");
    expect(classifyUploadError(new UploadHttpError("hf 403", 403, "hf_hub_error")).kind).toBe("hf_upstream");
    expect(uploadFailureKey("hf_upstream")).toBe("web_upload_err_hf_upstream");
    expect(classifyUploadError(new UploadHttpError("cfg", 503, "server_misconfigured")).kind).toBe(
      "server_not_configured",
    );
    expect(classifyUploadError(new UploadHttpError("big", 413, "payload_too_large")).kind).toBe("too_large");
    expect(classifyUploadError(new UploadHttpError("mock", 400, "mock_blocked")).kind).toBe("rejected");
    expect(classifyUploadError(new TypeError("Failed to fetch")).kind).toBe("network");

    const buf = new PersistentEpisodeBuffer({ dbName: `paxini_test_auth_${Date.now()}` });
    const eps = [];
    for (let i = 1; i <= 3; i++) {
      const b = await bundleFor(makeSyntheticCapturedPinch({ stiff: i % 2 === 0, seed: i }), i);
      eps.push(b);
      await buf.saveEpisode(b);
    }
    let calls = 0;
    const unauthorized: typeof fetch = async () => {
      calls++;
      return new Response(JSON.stringify({ ok: false, code: "unauthorized", error: "Invalid or missing upload access secret." }), {
        status: 401,
      });
    };
    const res = await flushBufferedShiftsToServer({
      buffer: buf,
      accessSecret: "wrong-secret-value",
      workerId: "worker_alice",
      maxArchiveBytes: eps[0].npzBytes.byteLength + EPISODE_ARCHIVE_OVERHEAD_BYTES + 1000,
      fetchImpl: unauthorized,
    });
    expect(calls).toBe(1); // stops after the first 401 instead of hammering every part
    expect(res.failures[0].kind).toBe("auth");
    expect(res.failures[0].status).toBe(401);
    expect(res.remainingPendingCount).toBe(3);
  });

  it("keeps demo and real recordings in separate IndexedDB databases", () => {
    expect(DEMO_EPISODE_DB_NAME).not.toBe(REAL_EPISODE_DB_NAME);
  });
});

describe("Worker label form, specimen numbering and browser checks", () => {
  const base: LabelForm = {
    task: "freshness",
    freshness: "verified_fresh",
    productIdentity: "baguette",
    batchId: "B20261227-01",
    operatorId: "worker_07",
  };

  it("requires verified ground truth and rejects names/emails as operator IDs", () => {
    expect(validateLabelForm(base)).toEqual([]);
    expect(validateLabelForm({ ...base, freshness: "" })).toContain("web_label_required_freshness");
    expect(validateLabelForm({ ...base, task: "product_identity", freshness: "" })).toEqual([]);
    expect(validateLabelForm({ ...base, productIdentity: "" })).toContain("web_label_required_product");
    expect(validateLabelForm({ ...base, batchId: "" })).toContain("web_label_required_batch");
    expect(validateLabelForm({ ...base, batchId: "B 1" })).toContain("web_label_invalid_batch");
    expect(validateLabelForm({ ...base, operatorId: "alice@bakery.com" })).toContain("web_label_invalid_operator");
    expect(validateLabelForm({ ...base, operatorId: "Alice Smith" })).toContain("web_label_invalid_operator");
    expect(labelSignature(base)).not.toBe(labelSignature({ ...base, freshness: "verified_stale" }));
  });

  it("numbers specimens like desktop Worker Mode and resumes after reload", () => {
    expect(specimenIdFor("B1", 3)).toBe("B1-S0003");
    expect(nextSpecimenIndex("B1", [])).toBe(1);
    expect(nextSpecimenIndex("B1", ["B1-S0001", "B1-S0004", "B2-S0009"])).toBe(5);
    expect(nextSpecimenIndex("B1", ["B1-S0002"], 7)).toBe(7);
  });

  it("flags third-party tokens so workers never paste a Hugging Face token", () => {
    expect(looksLikeForeignToken("hf_abcdefghijklmnop")).toBe(true);
    expect(looksLikeForeignToken(" sk-123")).toBe(true);
    expect(looksLikeForeignToken("bakery-shift-secret-2026")).toBe(false);
  });

  it("explains unsupported browsers and serial errors in actionable terms", () => {
    expect(gloveUnsupportedReasonKey(detectBrowserSupport({ navigator: { userAgent: "Firefox" }, isSecureContext: true }))).toBe(
      "web_browser_unsupported",
    );
    expect(
      gloveUnsupportedReasonKey(
        detectBrowserSupport({ navigator: { serial: {}, userAgent: "Chrome" }, isSecureContext: false }),
      ),
    ).toBe("web_insecure_context");
    expect(
      gloveUnsupportedReasonKey(
        detectBrowserSupport({ navigator: { serial: {}, userAgent: "Mozilla/5.0 (iPhone) Mobile" }, isSecureContext: true }),
      ),
    ).toBe("web_unsupported_mobile");
    expect(
      gloveUnsupportedReasonKey(detectBrowserSupport({ navigator: { serial: {}, userAgent: "Chrome" }, isSecureContext: true })),
    ).toBeNull();

    const notFound = Object.assign(new Error("No port selected by the user."), { name: "NotFoundError" });
    expect(describeConnectError(notFound).key).toBe("web_err_no_port_selected");
    const busy = Object.assign(new Error("Failed to open serial port."), { name: "NetworkError" });
    expect(describeConnectError(busy).key).toBe("web_err_port_busy");
    expect(describeConnectError(new Error("Timed out waiting for hs_response after 1200ms")).key).toBe(
      "web_err_no_response",
    );
    expect(describeConnectError(new Error("weird")).key).toBe("web_err_generic");
  });

  it("summarizes stored recordings for the pending list", async () => {
    const b = await bundleFor(makeSyntheticCapturedPinch({ stiff: false, seed: 5 }), 5);
    const row = toPendingRow({
      ...b,
      npzBytes: b.npzBytes,
      uploadAttempts: 2,
      lastError: "offline",
    });
    expect(row.specimenId).toBe("B20261227-01-S0005");
    expect(row.freshness).toBe("verified_fresh");
    expect(row.productIdentity).toBe("baguette");
    expect(row.status).toBe("failed");
  });
});
