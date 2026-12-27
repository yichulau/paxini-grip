import "fake-indexeddb/auto";
import { describe, expect, it } from "vitest";
import {
  buildEpisodeBundle,
  chunkEpisodesIntoShiftArchives,
  type BuiltEpisodeBundle,
} from "@/lib/archive";
import { PersistentEpisodeBuffer } from "@/lib/storage";
import {
  MockUploadBlockedError,
  flushBufferedShiftsToServer,
} from "@/lib/upload";
import { makeSyntheticCapturedPinch } from "./fixtures";

async function makeBundle(seed: number, isMock = false, shiftId = "20261227_web_shift"): Promise<BuiltEpisodeBundle> {
  return buildEpisodeBundle({
    pinch: makeSyntheticCapturedPinch({ stiff: seed % 2 === 1, seed, isMock }),
    selection: {
      task: "freshness",
      freshness: seed % 2 === 1 ? "verified_stale" : "verified_fresh",
      productIdentity: "white_sandwich_bread",
      batchId: "B20261227-01",
      specimenId: `B20261227-01-S${String(seed).padStart(4, "0")}`,
      operatorId: "worker_alice",
      deviceId: "ADAPTER_FW02.40",
    },
    firmwareVersion: "ADAPTER_FW02.40",
    shiftId,
    episodeSeq: seed,
    recordedAtUtc: `2026-12-27T10:00:${String(seed % 60).padStart(2, "0")}.000Z`,
  });
}

describe("IndexedDB persistence, shift chunking, and browser upload client", () => {
  it("splits large shifts into multiple valid self-contained shift zips under maxArchiveBytes", async () => {
    const eps = [
      await makeBundle(1),
      await makeBundle(2),
      await makeBundle(3),
      await makeBundle(4),
    ];

    // Single archive when limit is generous
    const single = await chunkEpisodesIntoShiftArchives({
      episodes: eps,
      shiftId: "20261227_big",
      workerId: "op_test",
      maxArchiveBytes: 3_500_000,
    });
    expect(single.length).toBe(1);
    expect(single[0].remotePath).toBe("shifts/2026-12-27/20261227_big.zip");
    expect(single[0].episodeCount).toBe(4);

    // Tight byte cap forces multi-part shift chunking (every part <= cap)
    const singleEpSize = eps[0].npzBytes.byteLength;
    const tightCap = Math.max(singleEpSize + 18_000, Math.floor(single[0].zipBytes.byteLength * 0.6));
    const chunked = await chunkEpisodesIntoShiftArchives({
      episodes: eps,
      shiftId: "20261227_big",
      workerId: "op_test",
      maxArchiveBytes: tightCap,
    });
    expect(chunked.length).toBeGreaterThanOrEqual(2);
    let totalEps = 0;
    for (let i = 0; i < chunked.length; i++) {
      expect(chunked[i].zipBytes.byteLength).toBeLessThanOrEqual(tightCap);
      expect(chunked[i].remotePath).toBe(
        `shifts/2026-12-27/20261227_big_part${String(i + 1).padStart(2, "0")}.zip`,
      );
      totalEps += chunked[i].episodeCount;
    }
    expect(totalEps).toBe(4);
  });

  it("persists recordings across buffer reopen, retains on dropped connection, and deletes only after confirmed upload", async () => {
    const dbName = `paxini_test_idb_${Date.now()}_1`;
    const buf1 = new PersistentEpisodeBuffer({ dbName });
    const ep1 = await makeBundle(10);
    const ep2 = await makeBundle(11);
    const ep3 = await makeBundle(12);
    await buf1.saveEpisode(ep1);
    await buf1.saveEpisode(ep2);
    await buf1.saveEpisode(ep3);

    // Simulate page reload by constructing a brand new buffer instance against the same DB
    const buf2 = new PersistentEpisodeBuffer({ dbName });
    const statsBefore = await buf2.getStats();
    expect(statsBefore.realPendingCount).toBe(3);

    // Force 2 chunks where chunk 1 succeeds and chunk 2 fails due to network drop
    let callNum = 0;
    const partialFetch: typeof fetch = async (_url, init) => {
      callNum++;
      const headers = init?.headers as Record<string, string>;
      if (callNum === 1) {
        return new Response(
          JSON.stringify({
            ok: true,
            uploaded: true,
            deduplicated: false,
            repoId: "YiChuLau/paxini-paper-bag-tactile-91hz",
            remotePath: `shifts/2026-12-27/${headers["X-Paxini-Shift-Id"]}.zip`,
            zipSha256: headers["X-Paxini-Zip-Sha256"],
            episodeCount: 2,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error("Network connection dropped");
    };

    const tightCap = ep1.npzBytes.byteLength * 2 + 22_000;
    const partialRes = await flushBufferedShiftsToServer({
      buffer: buf2,
      accessSecret: "super-secret-access-token-1234",
      workerId: "op_test",
      maxArchiveBytes: tightCap,
      fetchImpl: partialFetch,
    });

    expect(partialRes.uploadedParts.length).toBe(1);
    expect(partialRes.deletedEpisodeCount).toBeGreaterThan(0);
    expect(partialRes.remainingPendingCount).toBeGreaterThan(0);
    expect(partialRes.deletedEpisodeCount + partialRes.remainingPendingCount).toBe(3);
    expect(partialRes.errors.length).toBeGreaterThanOrEqual(1);

    // Reload again: remaining failed episodes MUST still be safely buffered with attempt count incremented
    const buf3 = new PersistentEpisodeBuffer({ dbName });
    const stillPending = await buf3.listRealPending();
    expect(stillPending.length).toBe(partialRes.remainingPendingCount);
    expect(stillPending[0].uploadAttempts).toBe(1);
    expect(stillPending[0].lastError).toContain("Network connection dropped");

    // Now network recovers -> retry uploads remaining episodes and clears IndexedDB
    const recoveryFetch: typeof fetch = async (_url, init) => {
      const headers = init?.headers as Record<string, string>;
      return new Response(
        JSON.stringify({
          ok: true,
          uploaded: true,
          deduplicated: false,
          repoId: "YiChuLau/paxini-paper-bag-tactile-91hz",
          remotePath: `shifts/2026-12-27/${headers["X-Paxini-Shift-Id"]}.zip`,
          zipSha256: headers["X-Paxini-Zip-Sha256"],
          episodeCount: stillPending.length,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const finalRes = await flushBufferedShiftsToServer({
      buffer: buf3,
      workerId: "op_test",
      fetchImpl: recoveryFetch,
    });
    expect(finalRes.errors).toEqual([]);
    expect(finalRes.remainingPendingCount).toBe(0);
    expect((await buf3.getStats()).realPendingCount).toBe(0);
  });

  it("uploads without an Authorization header when no accessSecret is provided", async () => {
    const dbName = `paxini_test_no_secret_${Date.now()}`;
    const buf = new PersistentEpisodeBuffer({ dbName });
    await buf.saveEpisode(await makeBundle(42));

    const seenHeaders: Array<Record<string, string>> = [];
    const spyFetch: typeof fetch = async (_url, init) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      seenHeaders.push(headers);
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

    const res = await flushBufferedShiftsToServer({
      buffer: buf,
      workerId: "op_test",
      fetchImpl: spyFetch,
    });
    expect(res.errors).toEqual([]);
    expect(res.uploadedParts.length).toBe(1);
    expect(seenHeaders[0].Authorization).toBeUndefined();
    expect(res.remainingPendingCount).toBe(0);
  });

  it("blocks mock/demo recordings client-side with zero network calls", async () => {
    const dbName = `paxini_test_mock_${Date.now()}`;
    const buf = new PersistentEpisodeBuffer({ dbName });
    const mockEp = await makeBundle(99, true);
    await buf.saveEpisode(mockEp);

    let fetchCalls = 0;
    const spyFetch: typeof fetch = async () => {
      fetchCalls++;
      return new Response("{}", { status: 200 });
    };

    await expect(
      flushBufferedShiftsToServer({
        buffer: buf,
        accessSecret: "super-secret-access-token-1234",
        workerId: "op_test",
        fetchImpl: spyFetch,
      }),
    ).rejects.toBeInstanceOf(MockUploadBlockedError);

    expect(fetchCalls).toBe(0);
  });
});
