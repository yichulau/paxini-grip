/**
 * Authoritative server-side shift archive validator & mock/provenance blocker.
 *
 * Inspects the actual uploaded `.zip` bytes before any Hugging Face API call:
 *   - Enforces path safety: strictly `shifts/<YYYY-MM-DD>/<shift_id>.zip`,
 *     never touching baseline `paper_bag_joint_391.zip`, `data/`, `seed/`,
 *     `models/`, `README.md`, or `.gitattributes`.
 *   - Blocks mock/demo/synthetic/replay/non-physical recordings server-side.
 *   - Blocks forbidden model-prediction ground truth sources.
 *   - Verifies `.npz` structure and zip integrity.
 */

import { createHash } from "node:crypto";
import { strFromU8, unzipSync } from "fflate";
import {
  FORBIDDEN_LABEL_SOURCES,
  NON_PHYSICAL_PROVENANCES,
  SHIFT_ARCHIVE_SCHEMA,
} from "../archive/schema";
import { MAX_UPLOAD_BODY_BYTES } from "./config";

const MAX_UNCOMPRESSED_ZIP_BYTES = 25 * 1024 * 1024;
const MAX_ZIP_ENTRIES = 600;
const DATE_UTC_RE = /^\d{4}-\d{2}-\d{2}$/;
const SHIFT_PATH_RE = /^shifts\/\d{4}-\d{2}-\d{2}\/[A-Za-z0-9._-]+\.zip$/;

const PROTECTED_ROOT_PREFIXES = ["data/", "seed/", "models/"];
const PROTECTED_FILENAMES = new Set([
  "paper_bag_joint_391.zip",
  "readme.md",
  ".gitattributes",
]);

const REQUIRED_NPZ_KEYS = [
  "timestamps_s.npy",
  "tactile_taxels.npy",
  "resultant_wrench.npy",
  "contact_metrics.npy",
  "phase_labels.npy",
];

export class ArchiveValidationError extends Error {
  readonly statusCode: number;
  readonly code: string;

  constructor(message: string, statusCode = 400, code = "invalid_archive") {
    super(message);
    this.name = "ArchiveValidationError";
    this.statusCode = statusCode;
    this.code = code;
  }
}

export interface ValidatedShiftArchive {
  shiftId: string;
  dateUtc: string;
  baseRemotePath: string;
  zipSha256: string;
  shiftContentSha256: string;
  episodeCount: number;
  workerId: string;
  zipBytes: Uint8Array;
}

export function sha256HexSync(data: Uint8Array): string {
  return createHash("sha256").update(data).digest("hex");
}

/**
 * Strictly validate a target path in the Hugging Face dataset repository.
 * Mirrors `paxini_grip/hf_sync.py::_validate_shift_remote_path`.
 */
export function validateShiftRemotePath(remotePath: string): string {
  const rp = (remotePath || "").trim().replace(/\\/g, "/");
  if (!SHIFT_PATH_RE.test(rp)) {
    throw new ArchiveValidationError(
      `Shift upload path must match 'shifts/<YYYY-MM-DD>/<name>.zip', got '${remotePath}'`,
      400,
      "invalid_remote_path",
    );
  }
  const parts = rp.split("/").filter(Boolean);
  if (parts.length !== 3 || parts.some((p) => p === "." || p === ".." || p.includes(".."))) {
    throw new ArchiveValidationError(
      `Path traversal or malformed path rejected: '${remotePath}'`,
      400,
      "invalid_remote_path",
    );
  }
  const low = rp.toLowerCase();
  for (const pref of PROTECTED_ROOT_PREFIXES) {
    if (low.startsWith(pref)) {
      throw new ArchiveValidationError(
        `Refusing to write to protected dataset prefix: '${remotePath}'`,
        400,
        "protected_path",
      );
    }
  }
  const filename = parts[parts.length - 1].toLowerCase();
  if (PROTECTED_FILENAMES.has(filename)) {
    throw new ArchiveValidationError(
      `Refusing to overwrite protected dataset file: '${remotePath}'`,
      400,
      "protected_path",
    );
  }
  return rp;
}

function assertCleanZipEntryPath(name: string): void {
  if (
    !name ||
    name.startsWith("/") ||
    name.startsWith("\\") ||
    name.includes("..") ||
    name.includes("\\")
  ) {
    throw new ArchiveValidationError(
      `Unsafe zip entry path rejected: '${name}'`,
      400,
      "unsafe_zip_entry",
    );
  }
}

function assertRealPhysicalProvenance(
  obj: Record<string, unknown>,
  context: string,
): void {
  if (obj.is_mock === true || obj.is_replay === true) {
    throw new ArchiveValidationError(
      `Blocked mock/demo/replay recording in ${context}: mock/synthetic data can never be uploaded to the real dataset.`,
      400,
      "mock_upload_blocked",
    );
  }

  const provBlock =
    obj.provenance && typeof obj.provenance === "object"
      ? (obj.provenance as Record<string, unknown>)
      : null;

  const srcProvValues = [
    obj.source_provenance,
    obj.original_source_provenance,
    provBlock?.source_provenance,
    provBlock?.original_source_provenance,
  ]
    .filter((v) => v !== undefined && v !== null)
    .map((v) => String(v).trim().toLowerCase());

  if (srcProvValues.length === 0) {
    throw new ArchiveValidationError(
      `Missing source_provenance in ${context} (fail-closed).`,
      400,
      "missing_provenance",
    );
  }

  for (const p of srcProvValues) {
    if (NON_PHYSICAL_PROVENANCES.has(p)) {
      throw new ArchiveValidationError(
        `Blocked non-physical provenance '${p}' in ${context}: only real physical recordings may be uploaded.`,
        400,
        "mock_upload_blocked",
      );
    }
    if (p !== "original_physical") {
      throw new ArchiveValidationError(
        `Unsupported source_provenance '${p}' in ${context}: expected 'original_physical'.`,
        400,
        "invalid_provenance",
      );
    }
  }

  const labelSources = [
    obj.ground_truth_source,
    obj.label_source,
    obj.label_provenance,
  ]
    .filter((v) => v !== undefined && v !== null && String(v).trim() !== "")
    .map((v) => String(v).trim().toLowerCase());

  for (const ls of labelSources) {
    if (
      FORBIDDEN_LABEL_SOURCES.has(ls) ||
      ls.startsWith("model_") ||
      ls.startsWith("inferred") ||
      ls.startsWith("pseudo")
    ) {
      throw new ArchiveValidationError(
        `Forbidden label_source '${ls}' in ${context}: model predictions cannot be ground truth.`,
        400,
        "forbidden_label_source",
      );
    }
  }
}

/**
 * Validate uploaded `.zip` bytes thoroughly on the server before pushing to Hugging Face.
 */
export function validateShiftArchiveBytes(
  zipBytes: Uint8Array,
  options?: {
    dateUtcHeader?: string | null;
    shiftIdHeader?: string | null;
    expectedZipSha256?: string | null;
    maxBodyBytes?: number;
  },
): ValidatedShiftArchive {
  const maxBytes = options?.maxBodyBytes ?? MAX_UPLOAD_BODY_BYTES;
  if (zipBytes.byteLength === 0) {
    throw new ArchiveValidationError("Empty upload body", 400, "empty_body");
  }
  if (zipBytes.byteLength > maxBytes) {
    throw new ArchiveValidationError(
      `Archive exceeds single-upload size limit (${zipBytes.byteLength} > ${maxBytes} bytes). Split into smaller shift chunks.`,
      413,
      "payload_too_large",
    );
  }

  const zipSha256 = sha256HexSync(zipBytes);
  const expectedSha = options?.expectedZipSha256?.trim().toLowerCase();
  if (expectedSha && expectedSha !== zipSha256) {
    throw new ArchiveValidationError(
      `SHA-256 mismatch: header ${expectedSha} != computed ${zipSha256}`,
      400,
      "sha256_mismatch",
    );
  }

  let entries: Record<string, Uint8Array>;
  try {
    entries = unzipSync(zipBytes);
  } catch {
    throw new ArchiveValidationError(
      "Uploaded body is not a valid ZIP archive",
      400,
      "not_a_zip",
    );
  }

  const entryNames = Object.keys(entries);
  if (entryNames.length === 0 || entryNames.length > MAX_ZIP_ENTRIES) {
    throw new ArchiveValidationError(
      `Invalid zip entry count: ${entryNames.length}`,
      400,
      "invalid_zip_entries",
    );
  }

  let totalUncompressed = 0;
  for (const name of entryNames) {
    assertCleanZipEntryPath(name);
    totalUncompressed += entries[name].byteLength;
    if (totalUncompressed > MAX_UNCOMPRESSED_ZIP_BYTES) {
      throw new ArchiveValidationError(
        "Uncompressed zip size exceeds safety limit",
        413,
        "zip_too_large",
      );
    }
  }

  // 1. Validate shift_meta.json
  const shiftMetaBytes = entries["shift_meta.json"];
  if (!shiftMetaBytes) {
    throw new ArchiveValidationError(
      "Archive missing required shift_meta.json",
      400,
      "missing_shift_meta",
    );
  }

  let shiftMeta: Record<string, unknown>;
  try {
    shiftMeta = JSON.parse(strFromU8(shiftMetaBytes)) as Record<string, unknown>;
  } catch {
    throw new ArchiveValidationError(
      "Corrupt shift_meta.json",
      400,
      "corrupt_shift_meta",
    );
  }

  if (shiftMeta.schema !== SHIFT_ARCHIVE_SCHEMA) {
    throw new ArchiveValidationError(
      `Invalid shift_meta.json schema: expected '${SHIFT_ARCHIVE_SCHEMA}', got '${String(shiftMeta.schema)}'`,
      400,
      "invalid_shift_schema",
    );
  }

  const provCounts = shiftMeta.source_provenance_counts as
    | Record<string, number>
    | undefined;
  if (!provCounts || typeof provCounts !== "object") {
    throw new ArchiveValidationError(
      "shift_meta.json missing source_provenance_counts",
      400,
      "missing_provenance",
    );
  }
  for (const [provKey, cnt] of Object.entries(provCounts)) {
    const norm = provKey.trim().toLowerCase();
    if (Number(cnt) > 0 && norm !== "original_physical") {
      throw new ArchiveValidationError(
        `Blocked non-physical provenance '${provKey}' in shift_meta.json`,
        400,
        "mock_upload_blocked",
      );
    }
  }

  // 2. Discover and validate manifests (both manifest.json and merged_manifest.json) + every episode
  const manifestPaths = entryNames.filter(
    (n) =>
      n === "manifest.json" ||
      n.endsWith("/manifest.json") ||
      n === "merged_manifest.json" ||
      n.endsWith("/merged_manifest.json"),
  );
  if (manifestPaths.length === 0) {
    throw new ArchiveValidationError(
      "Archive missing manifest.json",
      400,
      "missing_manifest",
    );
  }

  let verifiedEpisodeCount = 0;
  for (const mPath of manifestPaths) {
    const prefix = mPath.includes("/") ? mPath.slice(0, mPath.lastIndexOf("/") + 1) : "";
    let manifest: Record<string, unknown>;
    try {
      manifest = JSON.parse(strFromU8(entries[mPath])) as Record<string, unknown>;
    } catch {
      throw new ArchiveValidationError(
        `Corrupt manifest at ${mPath}`,
        400,
        "corrupt_manifest",
      );
    }

    const episodes = manifest.episodes;
    if (!Array.isArray(episodes) || episodes.length === 0) {
      throw new ArchiveValidationError(
        `Manifest ${mPath} contains no episodes`,
        400,
        "empty_manifest",
      );
    }

    for (const rawEp of episodes) {
      if (!rawEp || typeof rawEp !== "object") {
        throw new ArchiveValidationError(
          `Malformed episode entry in ${mPath}`,
          400,
          "invalid_episode",
        );
      }
      const ep = rawEp as Record<string, unknown>;
      const epId = String(ep.episode_id ?? "");
      assertRealPhysicalProvenance(ep, `${mPath}:${epId}`);

      const npzRel = String(ep.npz_file ?? "");
      const metaRel = String(ep.meta_file ?? "");
      const npzArc = `${prefix}${npzRel}`;
      const metaArc = `${prefix}${metaRel}`;

      const npzBuf = entries[npzArc];
      if (!npzBuf) {
        throw new ArchiveValidationError(
          `Missing .npz payload '${npzArc}' referenced by ${mPath}`,
          400,
          "missing_npz",
        );
      }

      // Verify .npz is a valid zip containing required .npy arrays
      let npzEntries: Record<string, Uint8Array>;
      try {
        npzEntries = unzipSync(npzBuf);
      } catch {
        throw new ArchiveValidationError(
          `Corrupt .npz archive at '${npzArc}'`,
          400,
          "corrupt_npz",
        );
      }
      for (const reqKey of REQUIRED_NPZ_KEYS) {
        if (!npzEntries[reqKey] || npzEntries[reqKey].byteLength < 10) {
          throw new ArchiveValidationError(
            `Episode '${npzArc}' missing required array '${reqKey}'`,
            400,
            "invalid_npz_arrays",
          );
        }
      }

      const metaBuf = entries[metaArc];
      if (!metaBuf) {
        throw new ArchiveValidationError(
          `Missing episode metadata '${metaArc}' referenced by ${mPath}`,
          400,
          "missing_episode_meta",
        );
      }

      let epMeta: Record<string, unknown>;
      try {
        epMeta = JSON.parse(strFromU8(metaBuf)) as Record<string, unknown>;
      } catch {
        throw new ArchiveValidationError(
          `Corrupt episode metadata '${metaArc}'`,
          400,
          "corrupt_episode_meta",
        );
      }
      assertRealPhysicalProvenance(epMeta, metaArc);

      const rawSha = String(
        epMeta.raw_tactile_sha256 ?? epMeta.content_sha256 ?? "",
      ).trim();
      if (!rawSha || rawSha.length < 32) {
        throw new ArchiveValidationError(
          `Episode '${metaArc}' missing raw_tactile_sha256`,
          400,
          "missing_tactile_hash",
        );
      }
      verifiedEpisodeCount++;
    }
  }

  if (verifiedEpisodeCount === 0) {
    throw new ArchiveValidationError(
      "Archive contains zero valid physical episodes",
      400,
      "no_valid_episodes",
    );
  }

  // 2b. Validate any corrections.jsonl files (must be valid JSONL with real physical provenance)
  const corrPaths = entryNames.filter(
    (n) => n === "corrections.jsonl" || n.endsWith("/corrections.jsonl"),
  );
  for (const cPath of corrPaths) {
    const lines = strFromU8(entries[cPath])
      .split(/\r?\n/)
      .map((ln) => ln.trim())
      .filter(Boolean);
    for (let li = 0; li < lines.length; li++) {
      let rec: Record<string, unknown>;
      try {
        rec = JSON.parse(lines[li]) as Record<string, unknown>;
      } catch {
        throw new ArchiveValidationError(
          `Corrupt JSONL record in ${cPath}:${li + 1}`,
          400,
          "corrupt_corrections",
        );
      }
      if (!rec || typeof rec !== "object") {
        throw new ArchiveValidationError(
          `Malformed correction record in ${cPath}:${li + 1}`,
          400,
          "corrupt_corrections",
        );
      }
      assertRealPhysicalProvenance(rec, `${cPath}:${li + 1}`);
    }
  }

  // 3. Resolve & validate target path under shifts/<YYYY-MM-DD>/<shift_id>.zip
  const rawShiftId = String(
    options?.shiftIdHeader?.trim() || shiftMeta.shift_id || "",
  ).trim();
  if (!rawShiftId || !/^[A-Za-z0-9._-]+$/.test(rawShiftId)) {
    throw new ArchiveValidationError(
      `Invalid shift_id '${rawShiftId}'`,
      400,
      "invalid_shift_id",
    );
  }

  const packedAt = String(shiftMeta.packed_at_utc ?? "");
  const dateUtc = (
    options?.dateUtcHeader?.trim() ||
    (DATE_UTC_RE.test(packedAt.slice(0, 10))
      ? packedAt.slice(0, 10)
      : new Date().toISOString().slice(0, 10))
  ).trim();

  if (!DATE_UTC_RE.test(dateUtc)) {
    throw new ArchiveValidationError(
      `Invalid UTC date '${dateUtc}' (expected YYYY-MM-DD)`,
      400,
      "invalid_date",
    );
  }

  const baseRemotePath = validateShiftRemotePath(
    `shifts/${dateUtc}/${rawShiftId}.zip`,
  );

  const shiftContentSha256 =
    String(shiftMeta.shift_content_sha256 ?? "").trim().toLowerCase() ||
    zipSha256;

  return {
    shiftId: rawShiftId,
    dateUtc,
    baseRemotePath,
    zipSha256,
    shiftContentSha256,
    episodeCount: verifiedEpisodeCount,
    workerId: String(shiftMeta.worker_id ?? "web_worker"),
    zipBytes,
  };
}
