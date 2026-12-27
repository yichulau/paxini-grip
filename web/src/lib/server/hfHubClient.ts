/**
 * Atomic, non-overwriting Hugging Face Dataset Hub HTTP client.
 *
 * Concurrency & overwrite-prevention guarantees:
 *   1. Reads current branch HEAD OID via `/api/datasets/{repo}/revision/main`.
 *   2. Reads existing files under `shifts/<date>` pinned to THAT exact commit
 *      via `/api/datasets/{repo}/tree/<headOid>/shifts/<date>` (following RFC 5988
 *      `Link: rel="next"` pagination), so a concurrent commit landing between the
 *      revision read and tree read can never hide an existing file under the same
 *      `parentCommit`.
 *   3. If the base path already exists:
 *        - Identical LFS SHA-256 (or Git blob SHA-1 for regular non-LFS blobs)
 *          -> returns `{ uploaded: false, deduplicated: true }` (no commit).
 *        - Different content -> NEVER overwrites! Disambiguates with content-hash
 *          suffix `shifts/<date>/<shift_id>_<contentTag12>.zip` (and falls back
 *          to `_<zipSha16>.zip`).
 *   4. Commits via `/api/datasets/{repo}/commit/main` with `parentCommit: headOid`.
 *      If two workers race concurrently, HF Hub returns `412 Precondition Failed`
 *      on the loser; this client refreshes `headOid` + pinned tree, disambiguates
 *      cleanly, and retries without ever overwriting the winner's commit or any
 *      baseline file.
 */

import { createHash } from "node:crypto";
import {
  ArchiveValidationError,
  validateShiftRemotePath,
  type ValidatedShiftArchive,
} from "./archiveValidator";

export interface ExistingRemoteFile {
  path: string;
  lfsSha256: string | null;
  oid: string | null;
}

export interface AtomicUploadResult {
  uploaded: boolean;
  deduplicated: boolean;
  repoId: string;
  remotePath: string;
  commitUrl?: string;
  commitOid?: string;
  zipSha256: string;
  episodeCount: number;
  attempts: number;
}

export interface HfHubClientOptions {
  token: string;
  repoId: string;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  maxConcurrencyRetries?: number;
  maxTreePages?: number;
}

class PreconditionFailedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PreconditionFailedError";
  }
}

export class HfHubError extends Error {
  readonly statusCode: number;
  constructor(message: string, statusCode: number) {
    super(message);
    this.name = "HfHubError";
    this.statusCode = statusCode;
  }
}

function encodeRepoId(repoId: string): string {
  return repoId
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

/**
 * Compute standard Git blob SHA-1 (`sha1("blob <size>\0<bytes>")`) so regular
 * (non-LFS) files on Hugging Face Hub deduplicate cleanly against `entry.oid`.
 */
export function computeGitBlobSha1(bytes: Uint8Array): string {
  return createHash("sha1")
    .update(`blob ${bytes.byteLength}\0`, "utf8")
    .update(bytes)
    .digest("hex");
}

/**
 * Parse RFC 5988 `Link` header for `rel="next"` and restrict to same-origin URLs
 * so the HF write token is never sent to an unexpected host.
 */
export function parseNextLink(
  linkHeader: string | null,
  baseUrl: string,
): string | null {
  if (!linkHeader) return null;
  const expectedOrigin = new URL(baseUrl).origin;
  const parts = linkHeader.split(",");
  for (const part of parts) {
    const match = part.match(/<([^>]+)>([\s\S]*)$/);
    if (!match) continue;
    const rawUrl = match[1].trim();
    const params = match[2];
    if (!/;\s*rel\s*=\s*(?:"next"|next)(?:\s*;|\s*$)/i.test(params)) {
      continue;
    }
    try {
      const resolved = new URL(rawUrl, baseUrl);
      if (resolved.origin !== expectedOrigin) {
        throw new HfHubError(
          `Refusing cross-origin pagination link: ${resolved.origin}`,
          502,
        );
      }
      return resolved.toString();
    } catch (err) {
      if (err instanceof HfHubError) throw err;
      return null;
    }
  }
  return null;
}

function isMatchingExistingFile(
  existing: ExistingRemoteFile,
  zipSha256: string,
  gitBlobSha1: string,
): boolean {
  if (existing.lfsSha256 !== null) {
    return existing.lfsSha256.toLowerCase() === zipSha256.toLowerCase();
  }
  if (existing.oid !== null) {
    return existing.oid.toLowerCase() === gitBlobSha1.toLowerCase();
  }
  return false;
}

export class HfDatasetHubClient {
  private readonly token: string;
  private readonly repoId: string;
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;
  private readonly maxConcurrencyRetries: number;
  private readonly maxTreePages: number;

  constructor(options: HfHubClientOptions) {
    this.token = options.token;
    this.repoId = options.repoId;
    this.baseUrl = (options.baseUrl ?? "https://huggingface.co").replace(
      /\/+$/,
      "",
    );
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.maxConcurrencyRetries = options.maxConcurrencyRetries ?? 5;
    this.maxTreePages = options.maxTreePages ?? 50;
  }

  private authHeaders(extra?: Record<string, string>): Record<string, string> {
    return {
      Authorization: `Bearer ${this.token}`,
      ...extra,
    };
  }

  async getMainHeadOid(): Promise<string> {
    const url = `${this.baseUrl}/api/datasets/${encodeRepoId(this.repoId)}/revision/main`;
    const res = await this.fetchImpl(url, {
      method: "GET",
      headers: this.authHeaders({ Accept: "application/json" }),
    });
    if (!res.ok) {
      throw new HfHubError(
        `Failed to fetch dataset revision/main (HTTP ${res.status})`,
        res.status,
      );
    }
    const json = (await res.json()) as { sha?: string };
    if (!json.sha || typeof json.sha !== "string") {
      throw new HfHubError(
        "Hugging Face revision/main response missing commit sha",
        502,
      );
    }
    return json.sha;
  }

  /**
   * List all existing files under `shifts/<dateUtc>` at a specific commit revision
   * (pinned to `headOid` during atomic uploads), following RFC 5988 `Link: rel="next"`
   * pagination up to `maxTreePages`.
   */
  async listShiftDateFiles(
    dateUtc: string,
    revision = "main",
  ): Promise<Map<string, ExistingRemoteFile>> {
    const map = new Map<string, ExistingRemoteFile>();
    let nextUrl: string | null =
      `${this.baseUrl}/api/datasets/${encodeRepoId(this.repoId)}/tree/${encodeURIComponent(revision)}/shifts/${encodeURIComponent(dateUtc)}`;

    for (let page = 1; page <= this.maxTreePages && nextUrl; page++) {
      const res = await this.fetchImpl(nextUrl, {
        method: "GET",
        headers: this.authHeaders({ Accept: "application/json" }),
      });
      if (res.status === 404 && page === 1) {
        return map;
      }
      if (!res.ok) {
        throw new HfHubError(
          `Failed to list shifts/${dateUtc} at ${revision} (HTTP ${res.status})`,
          res.status,
        );
      }
      const entries = (await res.json()) as Array<{
        path?: string;
        type?: string;
        oid?: string;
        lfs?: { oid?: string };
      }>;
      if (Array.isArray(entries)) {
        for (const e of entries) {
          if (!e.path) continue;
          map.set(e.path, {
            path: e.path,
            lfsSha256: e.lfs?.oid ? e.lfs.oid.toLowerCase() : null,
            oid: e.oid ? e.oid.toLowerCase() : null,
          });
        }
      }

      const candidateNext = parseNextLink(
        res.headers.get("link"),
        this.baseUrl,
      );
      if (candidateNext && page === this.maxTreePages) {
        throw new HfHubError(
          `Exceeded HF tree pagination cap (${this.maxTreePages} pages) for shifts/${dateUtc}`,
          502,
        );
      }
      nextUrl = candidateNext;
    }

    return map;
  }

  async preupload(
    remotePath: string,
    zipBytes: Uint8Array,
  ): Promise<"lfs" | "regular"> {
    const url = `${this.baseUrl}/api/datasets/${encodeRepoId(this.repoId)}/preupload/main`;
    const sample = Buffer.from(zipBytes.subarray(0, 512)).toString("base64");
    const res = await this.fetchImpl(url, {
      method: "POST",
      headers: this.authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        files: [
          {
            path: remotePath,
            size: zipBytes.byteLength,
            sample,
          },
        ],
      }),
    });
    if (!res.ok) {
      throw new HfHubError(
        `HF preupload failed (HTTP ${res.status})`,
        res.status,
      );
    }
    const json = (await res.json()) as {
      files?: Array<{ uploadMode?: string }>;
    };
    const mode = json.files?.[0]?.uploadMode;
    return mode === "regular" ? "regular" : "lfs";
  }

  async uploadLfsBlob(zipSha256: string, zipBytes: Uint8Array): Promise<void> {
    const batchUrl = `${this.baseUrl}/datasets/${encodeRepoId(this.repoId)}.git/info/lfs/objects/batch`;
    const res = await this.fetchImpl(batchUrl, {
      method: "POST",
      headers: this.authHeaders({
        Accept: "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
      }),
      body: JSON.stringify({
        operation: "upload",
        transfers: ["basic"],
        hash_algo: "sha256",
        objects: [
          {
            oid: zipSha256,
            size: zipBytes.byteLength,
          },
        ],
      }),
    });
    if (!res.ok) {
      throw new HfHubError(
        `HF LFS batch request failed (HTTP ${res.status})`,
        res.status,
      );
    }

    const batchJson = (await res.json()) as {
      objects?: Array<{
        oid: string;
        size: number;
        error?: { code: number; message: string };
        actions?: {
          upload?: { href: string; header?: Record<string, string> };
          verify?: { href: string; header?: Record<string, string> };
        };
      }>;
    };
    const obj = batchJson.objects?.[0];
    if (!obj) {
      throw new HfHubError("HF LFS batch returned no object entry", 502);
    }
    if (obj.error) {
      throw new HfHubError(
        `HF LFS object error ${obj.error.code}: ${obj.error.message}`,
        502,
      );
    }

    // If actions.upload is absent, HF LFS already stores this exact SHA-256 blob!
    if (obj.actions?.upload) {
      const putRes = await this.fetchImpl(obj.actions.upload.href, {
        method: "PUT",
        headers: obj.actions.upload.header ?? {},
        body: toArrayBuffer(zipBytes),
      });
      if (!putRes.ok) {
        throw new HfHubError(
          `HF LFS binary PUT failed (HTTP ${putRes.status})`,
          putRes.status,
        );
      }
    }

    if (obj.actions?.verify) {
      const verifyRes = await this.fetchImpl(obj.actions.verify.href, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(obj.actions.verify.header ?? {}),
        },
        body: JSON.stringify({ oid: zipSha256, size: zipBytes.byteLength }),
      });
      if (!verifyRes.ok) {
        throw new HfHubError(
          `HF LFS verify failed (HTTP ${verifyRes.status})`,
          verifyRes.status,
        );
      }
    }
  }

  async commitFile(params: {
    parentCommit: string;
    remotePath: string;
    uploadMode: "lfs" | "regular";
    zipBytes: Uint8Array;
    zipSha256: string;
    summary: string;
    description: string;
  }): Promise<{ commitUrl?: string; commitOid?: string }> {
    const safePath = validateShiftRemotePath(params.remotePath);
    const url = `${this.baseUrl}/api/datasets/${encodeRepoId(this.repoId)}/commit/main`;

    const headerLine = JSON.stringify({
      key: "header",
      value: {
        summary: params.summary,
        description: params.description,
        parentCommit: params.parentCommit,
      },
    });

    const opLine =
      params.uploadMode === "lfs"
        ? JSON.stringify({
            key: "lfsFile",
            value: {
              path: safePath,
              algo: "sha256",
              oid: params.zipSha256,
              size: params.zipBytes.byteLength,
            },
          })
        : JSON.stringify({
            key: "file",
            value: {
              path: safePath,
              encoding: "base64",
              content: Buffer.from(params.zipBytes).toString("base64"),
            },
          });

    const res = await this.fetchImpl(url, {
      method: "POST",
      headers: this.authHeaders({ "Content-Type": "application/x-ndjson" }),
      body: `${headerLine}\n${opLine}\n`,
    });

    if (res.status === 412) {
      throw new PreconditionFailedError(
        `Commit parentCommit ${params.parentCommit} is stale (concurrent write detected)`,
      );
    }
    if (!res.ok) {
      const errTxt = await res.text().catch(() => "");
      throw new HfHubError(
        `HF commit failed (HTTP ${res.status}): ${errTxt.slice(0, 200)}`,
        res.status,
      );
    }

    const json = (await res.json().catch(() => ({}))) as {
      commitUrl?: string;
      commitOid?: string;
    };
    return json;
  }

  /**
   * Resolve a collision-free shift path or detect an exact remote duplicate
   * (matching either LFS SHA-256 or regular Git blob SHA-1).
   * NEVER returns a path that already exists with different content.
   */
  resolveTargetPath(
    archive: ValidatedShiftArchive,
    existingFiles: Map<string, ExistingRemoteFile>,
  ): { path: string; deduplicated: boolean } {
    const gitBlobSha1 = computeGitBlobSha1(archive.zipBytes);
    const basePath = validateShiftRemotePath(archive.baseRemotePath);
    const existingBase = existingFiles.get(basePath);
    if (!existingBase) {
      return { path: basePath, deduplicated: false };
    }
    if (isMatchingExistingFile(existingBase, archive.zipSha256, gitBlobSha1)) {
      return { path: basePath, deduplicated: true };
    }

    // Collision with different content: disambiguate using deterministic content hash
    const contentTag = archive.shiftContentSha256.slice(0, 12);
    const cand1 = validateShiftRemotePath(
      `shifts/${archive.dateUtc}/${archive.shiftId}_${contentTag}.zip`,
    );
    const existing1 = existingFiles.get(cand1);
    if (!existing1) {
      return { path: cand1, deduplicated: false };
    }
    if (isMatchingExistingFile(existing1, archive.zipSha256, gitBlobSha1)) {
      return { path: cand1, deduplicated: true };
    }

    // Secondary disambiguation by zipSha256 prefix
    const zipTag = archive.zipSha256.slice(0, 16);
    const cand2 = validateShiftRemotePath(
      `shifts/${archive.dateUtc}/${archive.shiftId}_${zipTag}.zip`,
    );
    const existing2 = existingFiles.get(cand2);
    if (!existing2) {
      return { path: cand2, deduplicated: false };
    }
    if (isMatchingExistingFile(existing2, archive.zipSha256, gitBlobSha1)) {
      return { path: cand2, deduplicated: true };
    }

    throw new ArchiveValidationError(
      `Refusing to overwrite existing shift archive at ${cand2}`,
      409,
      "shift_collision_conflict",
    );
  }

  /**
   * Atomically upload a validated shift archive with pinned-revision tree reads
   * and `parentCommit` concurrency retry.
   */
  async uploadShiftZipAtomic(
    archive: ValidatedShiftArchive,
  ): Promise<AtomicUploadResult> {
    let lfsBlobUploaded = false;

    for (let attempt = 1; attempt <= this.maxConcurrencyRetries; attempt++) {
      // Strictly sequential: read HEAD commit first, then list the tree pinned to
      // that exact immutable commit OID so no concurrent commit can slip between
      // the tree check and parentCommit.
      const headOid = await this.getMainHeadOid();
      const existingFiles = await this.listShiftDateFiles(
        archive.dateUtc,
        headOid,
      );

      const { path: remotePath, deduplicated } = this.resolveTargetPath(
        archive,
        existingFiles,
      );
      if (deduplicated) {
        return {
          uploaded: false,
          deduplicated: true,
          repoId: this.repoId,
          remotePath,
          zipSha256: archive.zipSha256,
          episodeCount: archive.episodeCount,
          attempts: attempt,
        };
      }

      const uploadMode = await this.preupload(remotePath, archive.zipBytes);
      if (uploadMode === "lfs" && !lfsBlobUploaded) {
        await this.uploadLfsBlob(archive.zipSha256, archive.zipBytes);
        lfsBlobUploaded = true;
      }

      try {
        const committed = await this.commitFile({
          parentCommit: headOid,
          remotePath,
          uploadMode,
          zipBytes: archive.zipBytes,
          zipSha256: archive.zipSha256,
          summary: `Upload web shift ${archive.shiftId} (${archive.episodeCount} eps, worker=${archive.workerId})`,
          description: `Uploaded via Paxini Grip Web Collector (sha256=${archive.zipSha256})`,
        });
        return {
          uploaded: true,
          deduplicated: false,
          repoId: this.repoId,
          remotePath,
          commitUrl: committed.commitUrl,
          commitOid: committed.commitOid,
          zipSha256: archive.zipSha256,
          episodeCount: archive.episodeCount,
          attempts: attempt,
        };
      } catch (err) {
        if (err instanceof PreconditionFailedError) {
          if (attempt < this.maxConcurrencyRetries) {
            continue;
          }
          throw new HfHubError(
            "Concurrent upload conflict: exceeded retry attempts without overwriting",
            409,
          );
        }
        throw err;
      }
    }

    throw new HfHubError("Upload failed after retry budget", 409);
  }
}
