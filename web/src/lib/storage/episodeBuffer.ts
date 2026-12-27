/**
 * Persistent IndexedDB episode buffer for offline-first recording safety.
 *
 * Guarantees:
 *   - Every accepted recording is durably persisted in IndexedDB immediately
 *     so page reloads, tab crashes, or dropped Wi-Fi never lose data.
 *   - Episodes are deleted ONLY after the server explicitly confirms upload
 *     (or remote SHA-256 deduplication).
 *   - Mock/demo episodes are flagged `isMock: true` and segregated from real
 *     uploadable shifts.
 */

import type { BuiltEpisodeBundle } from "../archive/schema";

const DEFAULT_DB_NAME = "paxini_web_collector_v1";
const DB_VERSION = 1;
const STORE_EPISODES = "pending_episodes";

export interface StoredEpisodeRecord {
  episodeId: string;
  shiftId: string;
  recordedAtUtc: string;
  fingerTag: string;
  fingerNames: string[];
  nTaxelsPerFinger: number;
  npzBytes: Uint8Array;
  metaJson: Record<string, unknown>;
  manifestEntry: Record<string, unknown>;
  rawTactileSha256: string;
  activeContactTactileSha256: string;
  isMock: boolean;
  sourceProvenance: "original_physical" | "synthetic_fixture";
  undone: boolean;
  undoneAtUtc?: string | null;
  uploadAttempts: number;
  lastError: string | null;
}

export interface BufferStats {
  totalCount: number;
  realPendingCount: number;
  mockCount: number;
  totalBytes: number;
  shiftIds: string[];
}

function openDatabase(
  dbName: string,
  indexedDBImpl?: IDBFactory,
): Promise<IDBDatabase> {
  const idb = indexedDBImpl ?? globalThis.indexedDB;
  if (!idb) {
    return Promise.reject(new Error("IndexedDB is not available in this environment"));
  }
  return new Promise((resolve, reject) => {
    const req = idb.open(dbName, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_EPISODES)) {
        const store = db.createObjectStore(STORE_EPISODES, {
          keyPath: "episodeId",
        });
        store.createIndex("by_shift", "shiftId", { unique: false });
        store.createIndex("by_recorded", "recordedAtUtc", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () =>
      reject(req.error ?? new Error("Failed to open IndexedDB"));
  });
}

function runTx<T>(
  db: IDBDatabase,
  mode: IDBTransactionMode,
  fn: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_EPISODES, mode);
    const store = tx.objectStore(STORE_EPISODES);
    let resultValue: T;
    const req = fn(store);
    req.onsuccess = () => {
      resultValue = req.result;
    };
    req.onerror = () => reject(req.error ?? new Error("IndexedDB request error"));
    tx.oncomplete = () => resolve(resultValue);
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction error"));
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
  });
}

function normalizeStored(rec: StoredEpisodeRecord): StoredEpisodeRecord {
  // Structured clone in some browsers returns ArrayBuffer/Uint8Array copy
  const npzBytes =
    rec.npzBytes instanceof Uint8Array
      ? rec.npzBytes
      : new Uint8Array(rec.npzBytes as unknown as ArrayBuffer);
  return { ...rec, npzBytes };
}

export class PersistentEpisodeBuffer {
  private readonly dbName: string;
  private readonly idbFactory?: IDBFactory;

  constructor(options?: { dbName?: string; indexedDB?: IDBFactory }) {
    this.dbName = options?.dbName ?? DEFAULT_DB_NAME;
    this.idbFactory = options?.indexedDB;
  }

  private async withDb<T>(fn: (db: IDBDatabase) => Promise<T>): Promise<T> {
    const db = await openDatabase(this.dbName, this.idbFactory);
    try {
      return await fn(db);
    } finally {
      db.close();
    }
  }

  async saveEpisode(bundle: BuiltEpisodeBundle): Promise<StoredEpisodeRecord> {
    const record: StoredEpisodeRecord = {
      episodeId: bundle.episodeId,
      shiftId: bundle.shiftId,
      recordedAtUtc: bundle.recordedAtUtc,
      fingerTag: bundle.fingerTag,
      fingerNames: [...bundle.fingerNames],
      nTaxelsPerFinger: bundle.nTaxelsPerFinger,
      npzBytes: new Uint8Array(bundle.npzBytes),
      metaJson: bundle.metaJson,
      manifestEntry: bundle.manifestEntry,
      rawTactileSha256: bundle.rawTactileSha256,
      activeContactTactileSha256: bundle.activeContactTactileSha256,
      isMock: bundle.isMock,
      sourceProvenance: bundle.sourceProvenance,
      undone: bundle.undone,
      undoneAtUtc: bundle.undoneAtUtc ?? null,
      uploadAttempts: 0,
      lastError: null,
    };

    await this.withDb((db) =>
      runTx(db, "readwrite", (store) => store.put(record)),
    );
    return record;
  }

  async listAll(): Promise<StoredEpisodeRecord[]> {
    const rows = await this.withDb((db) =>
      runTx<StoredEpisodeRecord[]>(db, "readonly", (store) => store.getAll()),
    );
    return rows
      .map(normalizeStored)
      .sort((a, b) => a.recordedAtUtc.localeCompare(b.recordedAtUtc));
  }

  async listRealPending(): Promise<StoredEpisodeRecord[]> {
    const all = await this.listAll();
    return all.filter(
      (r) => !r.isMock && r.sourceProvenance === "original_physical",
    );
  }

  async getStats(): Promise<BufferStats> {
    const all = await this.listAll();
    let realPendingCount = 0;
    let mockCount = 0;
    let totalBytes = 0;
    const shifts = new Set<string>();
    for (const r of all) {
      totalBytes += r.npzBytes.byteLength;
      if (r.isMock || r.sourceProvenance !== "original_physical") {
        mockCount++;
      } else {
        realPendingCount++;
        shifts.add(r.shiftId);
      }
    }
    return {
      totalCount: all.length,
      realPendingCount,
      mockCount,
      totalBytes,
      shiftIds: Array.from(shifts).sort(),
    };
  }

  async markUndone(episodeId: string): Promise<StoredEpisodeRecord | null> {
    return this.withDb(async (db) => {
      const existing = await runTx<StoredEpisodeRecord | undefined>(
        db,
        "readonly",
        (store) => store.get(episodeId),
      );
      if (!existing) return null;
      const updated: StoredEpisodeRecord = {
        ...normalizeStored(existing),
        undone: true,
        undoneAtUtc: existing.undoneAtUtc ?? new Date().toISOString(),
      };
      await runTx(db, "readwrite", (store) => store.put(updated));
      return updated;
    });
  }

  async recordUploadError(episodeIds: readonly string[], errorMessage: string): Promise<void> {
    await this.withDb(async (db) => {
      for (const id of episodeIds) {
        const existing = await runTx<StoredEpisodeRecord | undefined>(
          db,
          "readonly",
          (store) => store.get(id),
        );
        if (!existing) continue;
        const updated: StoredEpisodeRecord = {
          ...normalizeStored(existing),
          uploadAttempts: existing.uploadAttempts + 1,
          lastError: errorMessage,
        };
        await runTx(db, "readwrite", (store) => store.put(updated));
      }
    });
  }

  /**
   * Delete episodes ONLY after the upload backend confirms persistence to HF.
   */
  async deleteConfirmedEpisodes(episodeIds: readonly string[]): Promise<number> {
    if (episodeIds.length === 0) return 0;
    return this.withDb(
      (db) =>
        new Promise<number>((resolve, reject) => {
          const tx = db.transaction(STORE_EPISODES, "readwrite");
          const store = tx.objectStore(STORE_EPISODES);
          for (const id of episodeIds) {
            store.delete(id);
          }
          tx.oncomplete = () => resolve(episodeIds.length);
          tx.onerror = () =>
            reject(tx.error ?? new Error("Failed to delete confirmed episodes"));
        }),
    );
  }

  /**
   * Clear local demo/mock recordings (never uploaded).
   */
  async clearMockEpisodes(): Promise<number> {
    const all = await this.listAll();
    const mockIds = all
      .filter((r) => r.isMock || r.sourceProvenance !== "original_physical")
      .map((r) => r.episodeId);
    return this.deleteConfirmedEpisodes(mockIds);
  }
}

/** IndexedDB database holding REAL glove recordings (the only uploadable store). */
export const REAL_EPISODE_DB_NAME = DEFAULT_DB_NAME;

/**
 * Separate IndexedDB database for demo-mode recordings, so synthetic frames can
 * never be mixed into the real upload queue (they are also `isMock`-flagged and
 * blocked by both the browser client and the server).
 */
export const DEMO_EPISODE_DB_NAME = "paxini_web_collector_demo_v1";

/**
 * Ask the browser to keep IndexedDB data even under storage pressure, so unsent
 * recordings are not evicted. Best effort: returns false when unsupported/denied.
 */
export async function requestPersistentStorage(): Promise<boolean> {
  try {
    const storage = (globalThis.navigator as Navigator | undefined)?.storage;
    if (!storage?.persist) return false;
    if (storage.persisted && (await storage.persisted())) return true;
    return await storage.persist();
  } catch {
    return false;
  }
}
