import { describe, expect, it } from "vitest";
import { strToU8, unzipSync, zipSync } from "fflate";
import { buildEpisodeBundle, packShiftArchive } from "@/lib/archive";
import {
  DEFAULT_PUBLIC_DATASET_REPO,
  computeGitBlobSha1,
  handleHealthRequest,
  handleUploadRequest,
  validateShiftRemotePath,
} from "@/lib/server";
import { makeSyntheticCapturedPinch } from "./fixtures";

const TEST_ENV_NO_SECRET: Record<string, string> = {
  PAXINI_HF_WRITE_TOKEN: "test_mock_write_token_value_1234567890",
  PAXINI_HF_DATASET_REPO: DEFAULT_PUBLIC_DATASET_REPO,
  PAXINI_HF_DATASET_ALLOWLIST: DEFAULT_PUBLIC_DATASET_REPO,
};

const TEST_ENV: Record<string, string> = {
  ...TEST_ENV_NO_SECRET,
  PAXINI_UPLOAD_ACCESS_SECRET: "paxini-test-access-secret-2026",
};

interface StoredMockFile {
  lfsSha256: string | null;
  oid: string;
  bytes: Uint8Array;
}

interface MockHfRepoState {
  headOid: string;
  commitSeq: number;
  files: Map<string, StoredMockFile>;
  treesByOid: Map<string, Map<string, StoredMockFile>>;
  lfsBlobs: Map<string, Uint8Array>;
  raceInjectOnce?: {
    path: string;
    otherSha256: string;
  };
  /**
   * Simulates a concurrent commit landing right between `getMainHeadOid()` and
   * `listShiftDateFiles(date, headOid)` — advancing `main` to a new commit while
   * keeping the old `headOid`'s tree snapshot unchanged.
   */
  concurrentCommitAfterRevisionOnce?: {
    path: string;
    otherSha256: string;
  };
  treePageSize?: number;
  forceUpstreamErrorStatus?: number;
  treeRequests: string[];
  commitAttempts: number;
  uploadMode: "lfs" | "regular";
}

function snapshotFiles(
  files: Map<string, StoredMockFile>,
): Map<string, StoredMockFile> {
  return new Map(files);
}

function createMockHfFetch(state: MockHfRepoState): typeof fetch {
  if (!state.treesByOid.has(state.headOid)) {
    state.treesByOid.set(state.headOid, snapshotFiles(state.files));
  }

  return async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    const method = (init?.method ?? "GET").toUpperCase();

    if (state.forceUpstreamErrorStatus !== undefined) {
      return new Response("Upstream HF failure", {
        status: state.forceUpstreamErrorStatus,
      });
    }

    // 1. GET /api/datasets/{repo}/revision/main
    if (method === "GET" && url.includes("/revision/main")) {
      const currentHead = state.headOid;
      if (state.concurrentCommitAfterRevisionOnce) {
        const raced = state.concurrentCommitAfterRevisionOnce;
        state.concurrentCommitAfterRevisionOnce = undefined;
        state.commitSeq++;
        const nextOid = `oid_between_rev_and_tree_${state.commitSeq}`;
        state.files.set(raced.path, {
          lfsSha256: raced.otherSha256,
          oid: raced.otherSha256,
          bytes: new Uint8Array([7, 7, 7]),
        });
        state.headOid = nextOid;
        state.treesByOid.set(nextOid, snapshotFiles(state.files));
      }
      return new Response(JSON.stringify({ sha: currentHead }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    // 2. GET /api/datasets/{repo}/tree/<rev>/shifts/<date>[?cursor=...]
    if (method === "GET" && url.includes("/tree/")) {
      state.treeRequests.push(url);
      const parsed = new URL(url);
      const afterTree = parsed.pathname.split("/tree/")[1];
      const slashIdx = afterTree.indexOf("/");
      const rev = decodeURIComponent(afterTree.slice(0, slashIdx));
      const prefix = decodeURIComponent(afterTree.slice(slashIdx + 1));

      const treeMap =
        rev === "main"
          ? state.files
          : state.treesByOid.get(rev) ?? new Map<string, StoredMockFile>();

      const allEntries = [];
      for (const [path, info] of treeMap.entries()) {
        if (path.startsWith(`${prefix}/`)) {
          allEntries.push({
            type: "file",
            path,
            oid: info.oid,
            ...(info.lfsSha256
              ? { lfs: { oid: info.lfsSha256, size: info.bytes.byteLength } }
              : {}),
          });
        }
      }
      allEntries.sort((a, b) => a.path.localeCompare(b.path));

      const pageSize = state.treePageSize ?? 1000;
      const cursor = Number(parsed.searchParams.get("cursor") ?? "0");
      if (allEntries.length === 0 && cursor === 0) {
        return new Response("Not Found", { status: 404 });
      }
      const slice = allEntries.slice(cursor, cursor + pageSize);
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
      };
      if (cursor + pageSize < allEntries.length) {
        const nextUrl = new URL(url);
        nextUrl.searchParams.set("cursor", String(cursor + pageSize));
        headers.Link = `<${nextUrl.toString()}>; rel="next"`;
      }
      return new Response(JSON.stringify(slice), { status: 200, headers });
    }

    // 3. POST /api/datasets/{repo}/preupload/main
    if (method === "POST" && url.includes("/preupload/main")) {
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        files: Array<{ path: string }>;
      };
      return new Response(
        JSON.stringify({
          files: body.files.map((f) => ({
            path: f.path,
            uploadMode: state.uploadMode,
            shouldIgnore: false,
          })),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    // 4. POST /datasets/{repo}.git/info/lfs/objects/batch
    if (method === "POST" && url.includes("/info/lfs/objects/batch")) {
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        objects: Array<{ oid: string; size: number }>;
      };
      const obj = body.objects[0];
      const alreadyStored = state.lfsBlobs.has(obj.oid);
      return new Response(
        JSON.stringify({
          transfer: "basic",
          objects: [
            {
              oid: obj.oid,
              size: obj.size,
              actions: alreadyStored
                ? undefined
                : {
                    upload: {
                      href: `https://mock-lfs.local/put/${obj.oid}`,
                      header: { "X-Mock-Lfs": "1" },
                    },
                    verify: {
                      href: `https://mock-lfs.local/verify/${obj.oid}`,
                      header: {},
                    },
                  },
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/vnd.git-lfs+json" } },
      );
    }

    // 5. PUT https://mock-lfs.local/put/{oid}
    if (method === "PUT" && url.startsWith("https://mock-lfs.local/put/")) {
      const oid = url.split("/put/")[1];
      const buf = new Uint8Array(init?.body as ArrayBuffer);
      state.lfsBlobs.set(oid, buf);
      return new Response("", { status: 200 });
    }

    // 6. POST https://mock-lfs.local/verify/{oid}
    if (method === "POST" && url.startsWith("https://mock-lfs.local/verify/")) {
      return new Response("{}", { status: 200 });
    }

    // 7. POST /api/datasets/{repo}/commit/main
    if (method === "POST" && url.includes("/commit/main")) {
      state.commitAttempts++;
      const lines = String(init?.body ?? "")
        .trim()
        .split("\n")
        .map((ln) => JSON.parse(ln));
      const header = lines[0].value as { parentCommit: string };
      const op = lines[1];

      if (state.raceInjectOnce) {
        const raced = state.raceInjectOnce;
        state.raceInjectOnce = undefined;
        state.commitSeq++;
        state.headOid = `oid_raced_${state.commitSeq}`;
        state.files.set(raced.path, {
          lfsSha256: raced.otherSha256,
          oid: raced.otherSha256,
          bytes: new Uint8Array([1, 2, 3]),
        });
        state.treesByOid.set(state.headOid, snapshotFiles(state.files));
        return new Response("Precondition Failed: parentCommit mismatch", {
          status: 412,
        });
      }

      if (header.parentCommit !== state.headOid) {
        return new Response("Precondition Failed", { status: 412 });
      }

      const targetPath = op.value.path as string;
      const isLfs = op.key === "lfsFile";
      const bytes = isLfs
        ? state.lfsBlobs.get(op.value.oid as string) ?? new Uint8Array(0)
        : new Uint8Array(Buffer.from(op.value.content as string, "base64"));
      const lfsSha256 = isLfs ? (op.value.oid as string) : null;
      const oid = isLfs ? (op.value.oid as string) : computeGitBlobSha1(bytes);

      state.commitSeq++;
      state.headOid = `oid_commit_${state.commitSeq}`;
      state.files.set(targetPath, { lfsSha256, oid, bytes });
      state.treesByOid.set(state.headOid, snapshotFiles(state.files));
      return new Response(
        JSON.stringify({
          commitOid: state.headOid,
          commitUrl: `https://huggingface.co/datasets/${DEFAULT_PUBLIC_DATASET_REPO}/commit/${state.headOid}`,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }

    return new Response(`Unexpected mock URL: ${method} ${url}`, { status: 500 });
  };
}

async function makePackedShift(opts: {
  seed: number;
  shiftId: string;
  isMock?: boolean;
}) {
  const ep = await buildEpisodeBundle({
    pinch: makeSyntheticCapturedPinch({
      stiff: opts.seed % 2 === 1,
      seed: opts.seed,
      isMock: opts.isMock,
    }),
    selection: {
      task: "freshness",
      freshness: opts.seed % 2 === 1 ? "verified_stale" : "verified_fresh",
      productIdentity: "white_sandwich_bread",
      batchId: "B20261227-SRV",
      specimenId: `SRV-S${opts.seed}`,
      operatorId: "op_server_test",
    },
    firmwareVersion: "ADAPTER_FW02.40",
    shiftId: opts.shiftId,
    episodeSeq: opts.seed,
    recordedAtUtc: "2026-12-27T11:00:00.000Z",
  });
  return packShiftArchive({
    episodes: [ep],
    shiftId: opts.shiftId,
    workerId: "op_server_test",
    dateUtc: "2026-12-27",
    packedAtUtc: "2026-12-27T11:00:05.000Z",
  });
}

function buildUploadHttpRequest(
  bytes: Uint8Array,
  headers?: Record<string, string>,
): Request {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Request("https://collector.example.vercel.app/api/upload", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${TEST_ENV.PAXINI_UPLOAD_ACCESS_SECRET}`,
      "Content-Type": "application/zip",
      ...headers,
    },
    body: copy.buffer,
  });
}

function makeFreshState(uploadMode: "lfs" | "regular" = "lfs"): MockHfRepoState {
  const files = new Map<string, StoredMockFile>([
    [
      "paper_bag_joint_391.zip",
      {
        lfsSha256: "baseline_sentinel_sha",
        oid: "baseline_sentinel_sha",
        bytes: new Uint8Array([9, 9, 9]),
      },
    ],
  ]);
  return {
    headOid: "oid_initial_0",
    commitSeq: 0,
    files,
    treesByOid: new Map([["oid_initial_0", snapshotFiles(files)]]),
    lfsBlobs: new Map(),
    treeRequests: [],
    commitAttempts: 0,
    uploadMode,
  };
}

describe("Vercel upload backend: fail-closed env, auth, mock blocking, overwrite, pagination & concurrency safety", () => {
  it("fails closed with 503 when server env vars are missing or placeholders", async () => {
    const archive = await makePackedShift({ seed: 1, shiftId: "shift_env_test" });
    const req = buildUploadHttpRequest(archive.zipBytes);

    const resMissing = await handleUploadRequest(req, { env: {} });
    expect(resMissing.status).toBe(503);
    expect(resMissing.body.code).toBe("server_misconfigured");

    const resPlaceholder = await handleUploadRequest(
      buildUploadHttpRequest(archive.zipBytes),
      {
        env: {
          PAXINI_HF_WRITE_TOKEN: "paste_your_token_here",
          PAXINI_UPLOAD_ACCESS_SECRET: "paxini-test-access-secret-2026",
        },
      },
    );
    expect(resPlaceholder.status).toBe(503);

    const healthFail = handleHealthRequest({});
    expect(healthFail.status).toBe(503);
    expect(healthFail.body.configured).toBe(false);

    const healthOk = handleHealthRequest(TEST_ENV);
    expect(healthOk.status).toBe(200);
    expect(healthOk.body.configured).toBe(true);

    // PAXINI_UPLOAD_ACCESS_SECRET is optional: configured is true when unset or blank
    const healthNoSecret = handleHealthRequest(TEST_ENV_NO_SECRET);
    expect(healthNoSecret.status).toBe(200);
    expect(healthNoSecret.body.configured).toBe(true);

    const healthBlankSecret = handleHealthRequest({
      ...TEST_ENV_NO_SECRET,
      PAXINI_UPLOAD_ACCESS_SECRET: "   ",
    });
    expect(healthBlankSecret.status).toBe(200);
    expect(healthBlankSecret.body.configured).toBe(true);

    // If someone sets a short/placeholder secret explicitly, fail closed with 503
    const healthBadSecret = handleHealthRequest({
      ...TEST_ENV_NO_SECRET,
      PAXINI_UPLOAD_ACCESS_SECRET: "short",
    });
    expect(healthBadSecret.status).toBe(503);
    expect(healthBadSecret.body.configured).toBe(false);
  });

  it("allows unauthenticated uploads and returns 400 empty_body (not 401) when PAXINI_UPLOAD_ACCESS_SECRET is unset", async () => {
    // Empty unauthenticated POST must return 400 empty_body, never 401
    const emptyReq = new Request("https://collector.example.vercel.app/api/upload", {
      method: "POST",
    });
    const emptyRes = await handleUploadRequest(emptyReq, { env: TEST_ENV_NO_SECRET });
    expect(emptyRes.status).toBe(400);
    expect(emptyRes.body.code).toBe("empty_body");

    // Valid physical archive succeeds without Authorization header
    const state = makeFreshState("lfs");
    const mockFetch = createMockHfFetch(state);
    const shift = await makePackedShift({ seed: 77, shiftId: "shift_no_secret" });
    const uploadReq = new Request("https://collector.example.vercel.app/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: new Uint8Array(shift.zipBytes).buffer,
    });
    const res = await handleUploadRequest(uploadReq, {
      env: TEST_ENV_NO_SECRET,
      fetchImpl: mockFetch,
    });
    expect(res.status).toBe(200);
    expect(res.body.uploaded).toBe(true);
    expect(res.body.remotePath).toBe("shifts/2026-12-27/shift_no_secret.zip");

    // Mock archive is still blocked even without an upload secret
    const mockShift = await makePackedShift({
      seed: 78,
      shiftId: "shift_no_secret_mock",
      isMock: true,
    });
    const mockRes = await handleUploadRequest(
      new Request("https://collector.example.vercel.app/api/upload", {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: new Uint8Array(mockShift.zipBytes).buffer,
      }),
      { env: TEST_ENV_NO_SECRET, fetchImpl: mockFetch },
    );
    expect(mockRes.status).toBe(400);
    expect(mockRes.body.code).toBe("mock_upload_blocked");
  });

  it("rejects missing or wrong access secret with 401 when PAXINI_UPLOAD_ACCESS_SECRET is set", async () => {
    const archive = await makePackedShift({ seed: 2, shiftId: "shift_auth_test" });

    const noAuth = await handleUploadRequest(
      new Request("https://collector.example.vercel.app/api/upload", {
        method: "POST",
        body: new Uint8Array(archive.zipBytes).buffer,
      }),
      { env: TEST_ENV },
    );
    expect(noAuth.status).toBe(401);
    expect(noAuth.body.code).toBe("unauthorized");

    const wrongAuth = await handleUploadRequest(
      buildUploadHttpRequest(archive.zipBytes, {
        Authorization: "Bearer wrong-secret-value",
      }),
      { env: TEST_ENV },
    );
    expect(wrongAuth.status).toBe(401);
    expect(wrongAuth.body.code).toBe("unauthorized");
  });

  it("maps upstream HF 401/403/404 to HTTP 502 hf_hub_error instead of client auth 401", async () => {
    const archive = await makePackedShift({ seed: 22, shiftId: "shift_upstream_err" });
    for (const upstreamStatus of [401, 403, 404]) {
      const state = makeFreshState();
      state.forceUpstreamErrorStatus = upstreamStatus;
      const res = await handleUploadRequest(
        buildUploadHttpRequest(archive.zipBytes),
        { env: TEST_ENV, fetchImpl: createMockHfFetch(state) },
      );
      expect(res.status).toBe(502);
      expect(res.body.code).toBe("hf_hub_error");
      expect(String(res.body.error)).not.toContain(TEST_ENV.PAXINI_HF_WRITE_TOKEN);
    }
  });

  it("blocks protected baseline paths and path traversal", () => {
    expect(() => validateShiftRemotePath("paper_bag_joint_391.zip")).toThrow();
    expect(() => validateShiftRemotePath("README.md")).toThrow();
    expect(() => validateShiftRemotePath("data/train.parquet")).toThrow();
    expect(() => validateShiftRemotePath("seed/base.zip")).toThrow();
    expect(() => validateShiftRemotePath("models/paper_bag_tacnet.npz")).toThrow();
    expect(() =>
      validateShiftRemotePath("shifts/2026-12-27/../../paper_bag_joint_391.zip"),
    ).toThrow();
    expect(() =>
      validateShiftRemotePath("shifts/2026-12-27/paper_bag_joint_391.zip"),
    ).toThrow();
    expect(
      validateShiftRemotePath("shifts/2026-12-27/20261227_web_01.zip"),
    ).toBe("shifts/2026-12-27/20261227_web_01.zip");
  });

  it("blocks mock/synthetic archives server-side (including inside merged_manifest.json) with zero HF calls", async () => {
    const mockArchive = await makePackedShift({
      seed: 3,
      shiftId: "shift_mock_attack",
      isMock: true,
    });
    let hfCalled = false;
    const spyFetch: typeof fetch = async () => {
      hfCalled = true;
      return new Response("{}", { status: 200 });
    };

    const res = await handleUploadRequest(
      buildUploadHttpRequest(mockArchive.zipBytes),
      { env: TEST_ENV, fetchImpl: spyFetch },
    );
    expect(res.status).toBe(400);
    expect(res.body.code).toBe("mock_upload_blocked");
    expect(hfCalled).toBe(false);

    // Also test a real archive that tries to smuggle a synthetic episode inside merged_manifest.json
    const realArchive = await makePackedShift({ seed: 4, shiftId: "shift_smuggle" });
    const unpacked = unzipSync(realArchive.zipBytes);
    const fakeMerged = {
      schema: "paxini_visuo_tactile_v2",
      episodes: [
        {
          episode_id: "ep_smuggled",
          source_provenance: "synthetic_fixture",
          is_mock: true,
          npz_file: "episodes/ep_smuggled.npz",
          meta_file: "episodes/ep_smuggled_meta.json",
        },
      ],
    };
    unpacked["merged_manifest.json"] = strToU8(JSON.stringify(fakeMerged));
    const smuggledZip = zipSync(unpacked);

    const smuggledRes = await handleUploadRequest(
      buildUploadHttpRequest(smuggledZip),
      { env: TEST_ENV, fetchImpl: spyFetch },
    );
    expect(smuggledRes.status).toBe(400);
    expect(smuggledRes.body.code).toBe("mock_upload_blocked");
    expect(hfCalled).toBe(false);
  });

  it("rejects payloads exceeding the 4.0 MiB single-request guard with 413", async () => {
    const big = new Uint8Array(4 * 1024 * 1024 + 128);
    const res = await handleUploadRequest(buildUploadHttpRequest(big), {
      env: TEST_ENV,
    });
    expect(res.status).toBe(413);
    expect(res.body.code).toBe("payload_too_large");
  });

  it("pins tree reads to headOid so a commit landing between revision and tree reads cannot overwrite an existing shift", async () => {
    const state = makeFreshState("lfs");
    const mockFetch = createMockHfFetch(state);
    const shift = await makePackedShift({ seed: 44, shiftId: "shift_between" });

    // Inject a concurrent commit landing RIGHT AFTER getMainHeadOid() returns oid_initial_0!
    state.concurrentCommitAfterRevisionOnce = {
      path: "shifts/2026-12-27/shift_between.zip",
      otherSha256: "concurrent_winner_sha256_11223344",
    };

    const res = await handleUploadRequest(
      buildUploadHttpRequest(shift.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );

    expect(res.status).toBe(200);
    expect(res.body.uploaded).toBe(true);
    expect(res.body.attempts).toBe(2);
    // First tree request was pinned to oid_initial_0 (NOT mutable /tree/main/),
    // second tree request was pinned to the new OID after 412 retry!
    expect(state.treeRequests[0]).toContain("/tree/oid_initial_0/shifts/2026-12-27");
    expect(state.treeRequests[1]).toContain("/tree/oid_between_rev_and_tree_1/shifts/2026-12-27");
    expect(res.body.remotePath).not.toBe("shifts/2026-12-27/shift_between.zip");
    // Concurrent winner's file MUST NOT be overwritten!
    expect(state.files.get("shifts/2026-12-27/shift_between.zip")?.lfsSha256).toBe(
      "concurrent_winner_sha256_11223344",
    );
    expect(state.files.get(String(res.body.remotePath))?.lfsSha256).toBe(
      shift.zipSha256,
    );
  });

  it("follows HF tree Link rel='next' pagination to detect existing shifts beyond page 1", async () => {
    const state = makeFreshState("lfs");
    state.treePageSize = 1; // force 1 entry per page!
    const shift = await makePackedShift({ seed: 55, shiftId: "shift_zzz_page2" });

    // Pre-populate 2 shifts so shift_zzz_page2 lands on page 2
    state.files.set("shifts/2026-12-27/shift_aaa_page1.zip", {
      lfsSha256: "page1_other_sha",
      oid: "page1_other_sha",
      bytes: new Uint8Array([1]),
    });
    state.files.set("shifts/2026-12-27/shift_zzz_page2.zip", {
      lfsSha256: shift.zipSha256,
      oid: shift.zipSha256,
      bytes: shift.zipBytes,
    });
    state.treesByOid.set(state.headOid, snapshotFiles(state.files));

    const res = await handleUploadRequest(
      buildUploadHttpRequest(shift.zipBytes),
      { env: TEST_ENV, fetchImpl: createMockHfFetch(state) },
    );
    expect(res.status).toBe(200);
    expect(res.body.uploaded).toBe(false);
    expect(res.body.deduplicated).toBe(true);
    expect(res.body.remotePath).toBe("shifts/2026-12-27/shift_zzz_page2.zip");
    expect(state.treeRequests.length).toBe(2); // followed Link rel="next" to page 2
    expect(state.commitAttempts).toBe(0);
  });

  it("deduplicates identical retries in regular (non-LFS) upload mode via Git blob SHA-1", async () => {
    const state = makeFreshState("regular");
    const mockFetch = createMockHfFetch(state);
    const shift = await makePackedShift({ seed: 66, shiftId: "shift_regular_mode" });

    const res1 = await handleUploadRequest(
      buildUploadHttpRequest(shift.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(res1.status).toBe(200);
    expect(res1.body.uploaded).toBe(true);
    expect(res1.body.remotePath).toBe("shifts/2026-12-27/shift_regular_mode.zip");

    const commitsAfterFirst = state.commitAttempts;
    const resRetry = await handleUploadRequest(
      buildUploadHttpRequest(shift.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(resRetry.status).toBe(200);
    expect(resRetry.body.uploaded).toBe(false);
    expect(resRetry.body.deduplicated).toBe(true);
    expect(resRetry.body.remotePath).toBe("shifts/2026-12-27/shift_regular_mode.zip");
    expect(state.commitAttempts).toBe(commitsAfterFirst);
  });

  it("uploads cleanly, deduplicates identical retries, and never overwrites colliding or racing shifts", async () => {
    const state = makeFreshState("lfs");
    const mockFetch = createMockHfFetch(state);

    // 1. First upload succeeds at shifts/2026-12-27/shift_alpha.zip
    const shiftV1 = await makePackedShift({ seed: 10, shiftId: "shift_alpha" });
    const res1 = await handleUploadRequest(
      buildUploadHttpRequest(shiftV1.zipBytes, {
        "X-Paxini-Zip-Sha256": shiftV1.zipSha256,
      }),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(res1.status).toBe(200);
    expect(res1.body.uploaded).toBe(true);
    expect(res1.body.remotePath).toBe("shifts/2026-12-27/shift_alpha.zip");

    // 2. Identical retry deduplicates cleanly without creating a duplicate commit
    const commitsBeforeRetry = state.commitAttempts;
    const resDup = await handleUploadRequest(
      buildUploadHttpRequest(shiftV1.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(resDup.status).toBe(200);
    expect(resDup.body.uploaded).toBe(false);
    expect(resDup.body.deduplicated).toBe(true);
    expect(state.commitAttempts).toBe(commitsBeforeRetry);

    // 3. Different content with same shift_id MUST NOT overwrite original shift_alpha.zip!
    const shiftV2 = await makePackedShift({ seed: 20, shiftId: "shift_alpha" });
    const resCollision = await handleUploadRequest(
      buildUploadHttpRequest(shiftV2.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(resCollision.status).toBe(200);
    expect(resCollision.body.uploaded).toBe(true);
    expect(resCollision.body.remotePath).not.toBe(
      "shifts/2026-12-27/shift_alpha.zip",
    );
    expect(String(resCollision.body.remotePath)).toMatch(
      /^shifts\/2026-12-27\/shift_alpha_[0-9a-f]{12}\.zip$/,
    );
    // Original shift_alpha.zip and baseline sentinel remain 100% intact!
    expect(state.files.get("shifts/2026-12-27/shift_alpha.zip")?.lfsSha256).toBe(
      shiftV1.zipSha256,
    );
    expect(state.files.get("paper_bag_joint_391.zip")?.lfsSha256).toBe(
      "baseline_sentinel_sha",
    );

    // 4. Concurrent race: inject 412 Precondition Failed as another worker commits shift_race.zip first
    const shiftRace = await makePackedShift({ seed: 30, shiftId: "shift_race" });
    state.raceInjectOnce = {
      path: "shifts/2026-12-27/shift_race.zip",
      otherSha256: "other_concurrent_worker_sha256_deadbeef",
    };

    const resRace = await handleUploadRequest(
      buildUploadHttpRequest(shiftRace.zipBytes),
      { env: TEST_ENV, fetchImpl: mockFetch },
    );
    expect(resRace.status).toBe(200);
    expect(resRace.body.uploaded).toBe(true);
    expect(resRace.body.attempts).toBe(2);
    expect(resRace.body.remotePath).not.toBe("shifts/2026-12-27/shift_race.zip");
    // Both concurrent uploads survive intact with zero overwrites!
    expect(state.files.get("shifts/2026-12-27/shift_race.zip")?.lfsSha256).toBe(
      "other_concurrent_worker_sha256_deadbeef",
    );
    expect(
      state.files.get(String(resRace.body.remotePath))?.lfsSha256,
    ).toBe(shiftRace.zipSha256);
  });
});
