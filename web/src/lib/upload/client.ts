/**
 * Browser upload client for sending buffered shift archives to `/api/upload`.
 *
 * Enforces:
 *   1. Client-side mock/demo blocking (refuses to upload any mock/synthetic episode).
 *   2. Automatic shift chunking into valid self-contained shift zips <= 3.5 MiB
 *      (staying safely under Vercel Hobby's ~4.5 MB request body limit).
 *   3. Safe IndexedDB deletion ONLY after confirmed HTTP 200 upload or dedup.
 */

import {
  DEFAULT_MAX_SHIFT_ARCHIVE_BYTES,
  chunkEpisodesIntoShiftArchives,
  packShiftArchive,
  type PackedShiftArchive,
} from "../archive/shiftArchive";
import { pseudonymizeIdentifier } from "../archive/schema";
import type { PersistentEpisodeBuffer, StoredEpisodeRecord } from "../storage/episodeBuffer";

export interface UploadPartResponse {
  ok: boolean;
  uploaded: boolean;
  deduplicated: boolean;
  repoId: string;
  remotePath: string;
  commitUrl?: string;
  zipSha256: string;
  episodeCount: number;
  error?: string;
}

export interface ShiftUploadBatchResult {
  uploadedParts: UploadPartResponse[];
  deletedEpisodeCount: number;
  remainingPendingCount: number;
  blockedMockCount: number;
  errors: string[];
  /** Structured failures (same order as `errors`) for actionable UI messages. */
  failures: UploadFailure[];
  /** Episodes too large for any single upload part; kept locally for backup export. */
  oversizedEpisodeIds: string[];
}

export type UploadFailureKind =
  | "auth"
  | "server_not_configured"
  | "hf_upstream"
  | "too_large"
  | "network"
  | "rejected"
  | "server_error";

export interface UploadFailure {
  shiftId: string;
  kind: UploadFailureKind;
  status: number | null;
  code: string | null;
  message: string;
  episodeIds: string[];
}

/**
 * Error raised for a non-2xx upload response, keeping the HTTP status and server
 * error code so the UI can show an actionable message (wrong secret, not configured...).
 */
export class UploadHttpError extends Error {
  readonly status: number;
  readonly code: string | null;
  constructor(message: string, status: number, code: string | null) {
    super(message);
    this.name = "UploadHttpError";
    this.status = status;
    this.code = code;
  }
}

/**
 * Conservative per-episode archive overhead (meta JSON + manifest + shift_meta + zip
 * headers). Episodes whose `.npz` plus this allowance exceed the part limit are packed
 * alone and measured exactly; if that single-episode archive still exceeds the limit
 * the episode can never be uploaded in one request and is held back locally (never
 * silently dropped) for backup export.
 */
export const EPISODE_ARCHIVE_OVERHEAD_BYTES = 64 * 1024;

export function classifyUploadError(err: unknown): {
  kind: UploadFailureKind;
  status: number | null;
  code: string | null;
  message: string;
} {
  const message = err instanceof Error ? err.message : String(err);
  if (err instanceof UploadHttpError) {
    const { status, code } = err;
    let kind: UploadFailureKind = "server_error";
    if (status === 401 && code === "unauthorized") kind = "auth";
    else if (status === 503 || code === "server_misconfigured") kind = "server_not_configured";
    else if (code === "hf_hub_error" || status === 401 || status === 403) kind = "hf_upstream";
    else if (status === 413 || code === "payload_too_large") kind = "too_large";
    else if (status >= 400 && status < 500) kind = "rejected";
    return { kind, status, code, message };
  }
  // fetch() rejects with TypeError on DNS failure, offline, CORS or dropped connection
  if (err instanceof TypeError || /network|failed to fetch|load failed/i.test(message)) {
    return { kind: "network", status: null, code: null, message };
  }
  return { kind: "server_error", status: null, code: null, message };
}

export class MockUploadBlockedError extends Error {
  constructor(message = "Mock/demo recordings cannot be uploaded to the real dataset.") {
    super(message);
    this.name = "MockUploadBlockedError";
  }
}

export async function uploadArchivePart(params: {
  archive: PackedShiftArchive;
  accessSecret?: string;
  endpointUrl?: string;
  fetchImpl?: typeof fetch;
}): Promise<UploadPartResponse> {
  const { archive, accessSecret } = params;
  const endpoint = params.endpointUrl ?? "/api/upload";
  const doFetch = params.fetchImpl ?? globalThis.fetch.bind(globalThis);

  // Copy to standalone ArrayBuffer for BodyInit compatibility
  const bodyCopy = new Uint8Array(archive.zipBytes.byteLength);
  bodyCopy.set(archive.zipBytes);

  const headers: Record<string, string> = {
    "Content-Type": "application/zip",
    "X-Paxini-Shift-Id": archive.shiftId,
    "X-Paxini-Date-Utc": archive.dateUtc,
    "X-Paxini-Zip-Sha256": archive.zipSha256,
    "X-Paxini-Content-Sha256": archive.shiftContentSha256,
  };
  const trimmedSecret = accessSecret?.trim();
  if (trimmedSecret) {
    headers.Authorization = `Bearer ${trimmedSecret}`;
  }

  const response = await doFetch(endpoint, {
    method: "POST",
    headers,
    body: bodyCopy.buffer,
  });

  const json = (await response.json().catch(() => ({}))) as Partial<UploadPartResponse> & {
    error?: string;
    code?: string;
  };
  if (!response.ok || !json.ok) {
    throw new UploadHttpError(
      json.error || `Upload failed with HTTP ${response.status}`,
      response.ok ? 502 : response.status,
      typeof json.code === "string" ? json.code : null,
    );
  }
  return json as UploadPartResponse;
}

/**
 * Flush all pending real physical recordings from IndexedDB to `/api/upload`.
 *
 * - Strictly refuses if only mock recordings exist or skips/blocks any mock records.
 * - Groups real episodes by `shiftId` and chunks each shift into <= 3.5 MiB parts.
 * - Deletes each part's episodes from IndexedDB ONLY after confirmed HTTP 200 success.
 */
export async function flushBufferedShiftsToServer(params: {
  buffer: PersistentEpisodeBuffer;
  accessSecret?: string;
  workerId: string;
  endpointUrl?: string;
  maxArchiveBytes?: number;
  fetchImpl?: typeof fetch;
  onPartProgress?: (info: {
    shiftId: string;
    partIndex: number;
    totalParts: number;
    remotePath?: string;
    status: "uploading" | "done" | "error";
    error?: string;
  }) => void;
}): Promise<ShiftUploadBatchResult> {
  const { buffer, accessSecret } = params;
  // shift_meta.worker_id is published in the PUBLIC dataset: always pseudonymize it
  // (idempotent for values that are already `op_<hex>` pseudonyms).
  const workerId = await pseudonymizeIdentifier(params.workerId || "web_worker", "op");
  const maxArchiveBytes = params.maxArchiveBytes ?? DEFAULT_MAX_SHIFT_ARCHIVE_BYTES;
  const all = await buffer.listAll();

  const realEpisodes: StoredEpisodeRecord[] = [];
  let blockedMockCount = 0;

  for (const ep of all) {
    if (ep.isMock || ep.sourceProvenance !== "original_physical") {
      blockedMockCount++;
      continue;
    }
    realEpisodes.push(ep);
  }

  if (realEpisodes.length === 0 && blockedMockCount > 0) {
    throw new MockUploadBlockedError();
  }

  if (realEpisodes.length === 0) {
    return {
      uploadedParts: [],
      deletedEpisodeCount: 0,
      remainingPendingCount: 0,
      blockedMockCount,
      errors: [],
      failures: [],
      oversizedEpisodeIds: [],
    };
  }

  const errors: string[] = [];
  const failures: UploadFailure[] = [];
  const pushFailure = async (shiftId: string, err: unknown, episodeIds: string[]) => {
    const c = classifyUploadError(err);
    errors.push(`${shiftId}: ${c.message}`);
    failures.push({ shiftId, ...c, episodeIds });
    await buffer.recordUploadError(episodeIds, c.message);
  };

  // Hold back episodes that can never fit in one upload part (kept locally, never dropped)
  const oversizedEpisodeIds: string[] = [];
  const uploadable: StoredEpisodeRecord[] = [];
  for (const ep of realEpisodes) {
    if (ep.npzBytes.byteLength + EPISODE_ARCHIVE_OVERHEAD_BYTES <= maxArchiveBytes) {
      uploadable.push(ep);
      continue;
    }
    // Near the limit: measure the exact single-episode archive size
    const probe = await packShiftArchive({
      episodes: [ep],
      shiftId: ep.shiftId,
      workerId,
      dateUtc: ep.recordedAtUtc.slice(0, 10),
    });
    if (probe.zipBytes.byteLength > maxArchiveBytes) {
      oversizedEpisodeIds.push(ep.episodeId);
    } else {
      uploadable.push(ep);
    }
  }
  if (oversizedEpisodeIds.length > 0) {
    await pushFailure(
      "oversized",
      new UploadHttpError(
        `${oversizedEpisodeIds.length} recording(s) exceed the ${maxArchiveBytes}-byte upload part limit; kept locally for backup export`,
        413,
        "episode_too_large",
      ),
      oversizedEpisodeIds,
    );
  }

  // Group real episodes by shiftId
  const byShift = new Map<string, StoredEpisodeRecord[]>();
  for (const ep of uploadable) {
    const list = byShift.get(ep.shiftId) ?? [];
    list.push(ep);
    byShift.set(ep.shiftId, list);
  }

  const uploadedParts: UploadPartResponse[] = [];
  let deletedEpisodeCount = 0;

  for (const [shiftId, eps] of byShift.entries()) {
    const dateUtc = eps[0].recordedAtUtc.slice(0, 10);
    let parts: PackedShiftArchive[];
    try {
      parts = await chunkEpisodesIntoShiftArchives({
        episodes: eps,
        shiftId,
        workerId,
        dateUtc,
        maxArchiveBytes,
      });
    } catch (err) {
      // Packing failure for one shift must not block other shifts
      await pushFailure(
        shiftId,
        new UploadHttpError(err instanceof Error ? err.message : String(err), 413, "episode_too_large"),
        eps.map((e) => e.episodeId),
      );
      continue;
    }

    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      params.onPartProgress?.({
        shiftId: part.shiftId,
        partIndex: i + 1,
        totalParts: parts.length,
        status: "uploading",
      });

      try {
        const res = await uploadArchivePart({
          archive: part,
          accessSecret,
          endpointUrl: params.endpointUrl,
          fetchImpl: params.fetchImpl,
        });
        uploadedParts.push(res);

        // CRITICAL: Delete from IndexedDB ONLY after confirmed upload / remote dedup!
        if (res.ok && (res.uploaded || res.deduplicated)) {
          deletedEpisodeCount += await buffer.deleteConfirmedEpisodes(
            part.episodeIds,
          );
        }

        params.onPartProgress?.({
          shiftId: part.shiftId,
          partIndex: i + 1,
          totalParts: parts.length,
          remotePath: res.remotePath,
          status: "done",
        });
      } catch (err) {
        await pushFailure(part.shiftId, err, part.episodeIds);
        params.onPartProgress?.({
          shiftId: part.shiftId,
          partIndex: i + 1,
          totalParts: parts.length,
          status: "error",
          error: err instanceof Error ? err.message : String(err),
        });
        const kind = classifyUploadError(err).kind;
        if (
          kind === "auth" ||
          kind === "server_not_configured" ||
          kind === "hf_upstream" ||
          kind === "network"
        ) {
          // Every remaining part would fail the same way: stop early, keep data locally.
          const remaining = await buffer.listRealPending();
          return {
            uploadedParts,
            deletedEpisodeCount,
            remainingPendingCount: remaining.length,
            blockedMockCount,
            errors,
            failures,
            oversizedEpisodeIds,
          };
        }
      }
    }
  }

  const remaining = await buffer.listRealPending();
  return {
    uploadedParts,
    deletedEpisodeCount,
    remainingPendingCount: remaining.length,
    blockedMockCount,
    errors,
    failures,
    oversizedEpisodeIds,
  };
}

/**
 * Build local backup copies of every pending real recording: one complete,
 * uncapped `paxini_factory_shift_v2` archive per shift. The worker can save these
 * to disk so unsent (or oversized) recordings remain recoverable. Never uploads.
 */
export async function buildLocalBackupArchives(params: {
  buffer: PersistentEpisodeBuffer;
  workerId: string;
}): Promise<PackedShiftArchive[]> {
  const pending = await params.buffer.listRealPending();
  if (pending.length === 0) return [];
  const workerId = await pseudonymizeIdentifier(params.workerId || "web_worker", "op");
  const byShift = new Map<string, StoredEpisodeRecord[]>();
  for (const ep of pending) {
    const list = byShift.get(ep.shiftId) ?? [];
    list.push(ep);
    byShift.set(ep.shiftId, list);
  }
  const out: PackedShiftArchive[] = [];
  for (const [shiftId, eps] of byShift.entries()) {
    out.push(
      await packShiftArchive({
        episodes: eps,
        shiftId,
        workerId,
        dateUtc: eps[0].recordedAtUtc.slice(0, 10),
      }),
    );
  }
  return out;
}
