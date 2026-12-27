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
  type PackedShiftArchive,
} from "../archive/shiftArchive";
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
}

export class MockUploadBlockedError extends Error {
  constructor(message = "Mock/demo recordings cannot be uploaded to the real dataset.") {
    super(message);
    this.name = "MockUploadBlockedError";
  }
}

export async function uploadArchivePart(params: {
  archive: PackedShiftArchive;
  accessSecret: string;
  endpointUrl?: string;
  fetchImpl?: typeof fetch;
}): Promise<UploadPartResponse> {
  const { archive, accessSecret } = params;
  const endpoint = params.endpointUrl ?? "/api/upload";
  const doFetch = params.fetchImpl ?? globalThis.fetch.bind(globalThis);

  if (!accessSecret.trim()) {
    throw new Error("Upload access secret is required");
  }

  // Copy to standalone ArrayBuffer for BodyInit compatibility
  const bodyCopy = new Uint8Array(archive.zipBytes.byteLength);
  bodyCopy.set(archive.zipBytes);

  const response = await doFetch(endpoint, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${accessSecret.trim()}`,
      "Content-Type": "application/zip",
      "X-Paxini-Shift-Id": archive.shiftId,
      "X-Paxini-Date-Utc": archive.dateUtc,
      "X-Paxini-Zip-Sha256": archive.zipSha256,
      "X-Paxini-Content-Sha256": archive.shiftContentSha256,
    },
    body: bodyCopy.buffer,
  });

  const json = (await response.json().catch(() => ({}))) as Partial<UploadPartResponse> & {
    error?: string;
  };
  if (!response.ok || !json.ok) {
    throw new Error(
      json.error || `Upload failed with HTTP ${response.status}`,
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
  accessSecret: string;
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
  const { buffer, accessSecret, workerId } = params;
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
    };
  }

  // Group real episodes by shiftId
  const byShift = new Map<string, StoredEpisodeRecord[]>();
  for (const ep of realEpisodes) {
    const list = byShift.get(ep.shiftId) ?? [];
    list.push(ep);
    byShift.set(ep.shiftId, list);
  }

  const uploadedParts: UploadPartResponse[] = [];
  let deletedEpisodeCount = 0;
  const errors: string[] = [];

  for (const [shiftId, eps] of byShift.entries()) {
    const dateUtc = eps[0].recordedAtUtc.slice(0, 10);
    const parts = await chunkEpisodesIntoShiftArchives({
      episodes: eps,
      shiftId,
      workerId,
      dateUtc,
      maxArchiveBytes: params.maxArchiveBytes ?? DEFAULT_MAX_SHIFT_ARCHIVE_BYTES,
    });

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
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${part.shiftId}: ${msg}`);
        await buffer.recordUploadError(part.episodeIds, msg);
        params.onPartProgress?.({
          shiftId: part.shiftId,
          partIndex: i + 1,
          totalParts: parts.length,
          status: "error",
          error: msg,
        });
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
  };
}
