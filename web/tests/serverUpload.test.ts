import { describe, expect, it } from "vitest";
import { buildEpisodeBundle, packShiftArchive } from "@/lib/archive";
import {
  DEFAULT_PUBLIC_DATASET_REPO,
  handleHealthRequest,
  handleUploadRequest,
  validateShiftRemotePath,
} from "@/lib/server";
import { makeSyntheticCapturedPinch } from "./fixtures";

const TEST_ENV: Record<string, string> = {
  PAXINI_HF_WRITE_TOKEN: "test_mock_write_token_value_1234567890",
  PAXINI_UPLOAD_ACCESS_SECRET: "paxini-test-access-secret-2026",
  PAXINI_HF_DATASET_REPO: DEFAULT_PUBLIC_DATASET_REPO,
  PAXINI_HF_DATASET_ALLOWLIST: DEFAULT_PUBLIC_DATASET_REPO,
};

interface MockHfRepoState {
  headOid: string;
  commitSeq: number;
  files: Map<string, { sha256: string; bytes: Uint8Array }>;
  lfsBlobs: Map<string, Uint8Array>;
  raceInjectOnce?: {
    path: string;
    otherSha256: string;
  };
  commitAttempts: number;
  uploadMode: "lfs" | "regular";
}

function createMockHfFetch(state: MockHfRepoState): typeof fetch {
  return async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    const method = (init?.method ?? "GET").toUpperCase();

    // 1. GET /api/datasets/{repo}/revision/main
    if (method === "GET" && url.includes("/revision/main")) {
      return new Response(JSON.stringify({ sha: state.headOid }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    // 2. GET /api/datasets/{repo}/tree/main/shifts/{date}
    if (method === "GET" && url.includes("/tree/main/shifts/")) {
      const prefix = url.split("/tree/main/")[1];
      const list = [];
      for (const [path, info] of state.files.entries()) {
        if (path.startsWith(`${prefix}/`)) {
          list.push({
            type: "file",
            path,
            oid: info.sha256,
            lfs: { oid: info.sha256, size: info.bytes.byteLength },
          });
        }
      }
      if (list.length === 0) {
        return new Response("Not Found", { status: 404 });
      }
      return new Response(JSON.stringify(list), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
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

      // Simulate concurrent upload winning the race right before this commit lands!
      if (state.raceInjectOnce) {
        const raced = state.raceInjectOnce;
        state.raceInjectOnce = undefined;
        state.commitSeq++;
        state.headOid = `oid_raced_${state.commitSeq}`;
        state.files.set(raced.path, {
          sha256: raced.otherSha256,
          bytes: new Uint8Array([1, 2, 3]),
        });
        return new Response("Precondition Failed: parentCommit mismatch", {
          status: 412,
        });
      }

      if (header.parentCommit !== state.headOid) {
        return new Response("Precondition Failed", { status: 412 });
      }

      const targetPath = op.value.path as string;
      const sha =
        op.key === "lfsFile"
          ? (op.value.oid as string)
          : "regular_file_sha";
      const bytes =
        op.key === "lfsFile"
          ? state.lfsBlobs.get(sha) ?? new Uint8Array(0)
          : new Uint8Array(Buffer.from(op.value.content as string, "base64"));

      state.commitSeq++;
      state.headOid = `oid_commit_${state.commitSeq}`;
      state.files.set(targetPath, { sha256: sha, bytes });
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

describe("Vercel upload backend: fail-closed env, auth, mock blocking, overwrite & concurrency safety", () => {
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
  });

  it("rejects missing or wrong access secret with 401", async () => {
    const archive = await makePackedShift({ seed: 2, shiftId: "shift_auth_test" });

    const noAuth = await handleUploadRequest(
      new Request("https://collector.example.vercel.app/api/upload", {
        method: "POST",
        body: new Uint8Array(archive.zipBytes).buffer,
      }),
      { env: TEST_ENV },
    );
    expect(noAuth.status).toBe(401);

    const wrongAuth = await handleUploadRequest(
      buildUploadHttpRequest(archive.zipBytes, {
        Authorization: "Bearer wrong-secret-value",
      }),
      { env: TEST_ENV },
    );
    expect(wrongAuth.status).toBe(401);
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

  it("blocks mock/synthetic archives server-side with 400 and makes zero HF calls", async () => {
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
  });

  it("rejects payloads exceeding the 4.0 MiB single-request guard with 413", async () => {
    const big = new Uint8Array(4 * 1024 * 1024 + 128);
    const res = await handleUploadRequest(buildUploadHttpRequest(big), {
      env: TEST_ENV,
    });
    expect(res.status).toBe(413);
    expect(res.body.code).toBe("payload_too_large");
  });

  it("uploads cleanly, deduplicates identical retries, and never overwrites colliding or racing shifts", async () => {
    const state: MockHfRepoState = {
      headOid: "oid_initial_0",
      commitSeq: 0,
      files: new Map([
        [
          "paper_bag_joint_391.zip",
          { sha256: "baseline_sentinel_sha", bytes: new Uint8Array([9, 9, 9]) },
        ],
      ]),
      lfsBlobs: new Map(),
      commitAttempts: 0,
      uploadMode: "lfs",
    };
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
    expect(state.files.get("shifts/2026-12-27/shift_alpha.zip")?.sha256).toBe(
      shiftV1.zipSha256,
    );
    expect(state.files.get("paper_bag_joint_391.zip")?.sha256).toBe(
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
    expect(state.files.get("shifts/2026-12-27/shift_race.zip")?.sha256).toBe(
      "other_concurrent_worker_sha256_deadbeef",
    );
    expect(
      state.files.get(String(resRace.body.remotePath))?.sha256,
    ).toBe(shiftRace.zipSha256);
  });
});
