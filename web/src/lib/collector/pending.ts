/**
 * Worker-facing summary rows for recordings stored on this computer.
 */

import type { StoredEpisodeRecord } from "../storage/episodeBuffer";

export type PendingStatus = "waiting" | "failed" | "undone" | "demo";

export interface PendingRow {
  episodeId: string;
  recordedAtUtc: string;
  specimenId: string;
  batchId: string;
  freshness: string | null;
  productIdentity: string | null;
  status: PendingStatus;
  attempts: number;
  lastError: string | null;
  bytes: number;
}

function str(v: unknown): string | null {
  return typeof v === "string" && v ? v : null;
}

export function toPendingRow(rec: StoredEpisodeRecord): PendingRow {
  const meta = rec.metaJson ?? {};
  const status: PendingStatus =
    rec.isMock || rec.sourceProvenance !== "original_physical"
      ? "demo"
      : rec.undone
        ? "undone"
        : rec.lastError
          ? "failed"
          : "waiting";
  return {
    episodeId: rec.episodeId,
    recordedAtUtc: rec.recordedAtUtc,
    specimenId: str(meta.physical_specimen_id) ?? str(meta.specimen_id) ?? rec.episodeId,
    batchId: str(meta.batch_id) ?? "",
    freshness: str(meta.freshness),
    productIdentity: str(meta.product_identity),
    status,
    attempts: rec.uploadAttempts,
    lastError: rec.lastError,
    bytes: rec.npzBytes.byteLength,
  };
}
