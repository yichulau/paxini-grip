/**
 * Shift archive `.zip` packager and Vercel-safe chunker (< 3.5 MiB per archive).
 *
 * Produces byte-compatible `paxini_factory_shift_v2` archives matching
 * `paxini_grip/hf_sync.py::pack_shift_archive` (including exact
 * `episode_state_hashes`, `corrections.jsonl` + `corrections_sha256`, and
 * `shift_content_sha256`), accepted directly by `deploy/paxini_data_sync.py`
 * and `paxini_grip/task_training.py`.
 */

import { strToU8, zipSync } from "fflate";
import {
  MANIFEST_SCHEMA_VERSION,
  SHIFT_ARCHIVE_SCHEMA,
  type BuiltEpisodeBundle,
} from "./schema";
import { sha256Hex } from "./tactileHash";

/**
 * Default max compressed archive size per upload part (3.5 MiB), staying safely
 * below Vercel Serverless Function's ~4.5 MB request body limit with room for
 * JSON/multipart framing overhead and $0 extra storage services.
 */
export const DEFAULT_MAX_SHIFT_ARCHIVE_BYTES = 3_500_000;

export const CORRECTION_AUDIT_SCHEMA = "paxini_correction_audit_v1";

export interface PackedShiftArchive {
  shiftId: string;
  dateUtc: string; // YYYY-MM-DD
  remotePath: string; // shifts/<YYYY-MM-DD>/<shift_id>.zip
  zipBytes: Uint8Array;
  zipSha256: string;
  shiftContentSha256: string;
  episodeIds: string[];
  episodeCount: number;
  shiftMeta: Record<string, unknown>;
}

const SAFE_SHIFT_ID_RE = /[^A-Za-z0-9._-]+/g;

export function sanitizeShiftId(shiftId: string): string {
  const cleaned = (shiftId || "")
    .trim()
    .replace(SAFE_SHIFT_ID_RE, "_")
    .replace(/^[._-]+|[._-]+$/g, "");
  if (
    !cleaned ||
    cleaned.toLowerCase() === "paper_bag_joint_391" ||
    cleaned.toLowerCase() === "readme" ||
    cleaned.toLowerCase() === "gitattributes"
  ) {
    return "web_shift";
  }
  return cleaned;
}

/**
 * Deterministic JSON serializer matching Python's `json.dumps(obj, sort_keys=True)`
 * (alphabetically sorted keys, `", "` and `": "` separators) so SHA-256 digests
 * computed in JS match `paxini_grip/hf_sync.py::_episode_logical_state_sha256`
 * byte-for-byte.
 */
export function pyJsonDumpsSorted(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean" || typeof value === "number") {
    return JSON.stringify(value);
  }
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => pyJsonDumpsSorted(item)).join(", ")}]`;
  }
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort();
    const parts = keys.map(
      (k) => `${JSON.stringify(k)}: ${pyJsonDumpsSorted(obj[k])}`,
    );
    return `{${parts.join(", ")}}`;
  }
  return JSON.stringify(String(value));
}

/**
 * Compare POSIX archive paths identically to Python `sorted(Path.rglob("*"))`,
 * which compares path component tuples `(part0, part1, ...)`.
 */
function comparePathParts(a: string, b: string): number {
  const pa = a.split("/");
  const pb = b.split("/");
  const n = Math.min(pa.length, pb.length);
  for (let i = 0; i < n; i++) {
    if (pa[i] !== pb[i]) {
      return pa[i] < pb[i] ? -1 : 1;
    }
  }
  return pa.length - pb.length;
}

/**
 * Compute `_episode_logical_state_sha256` byte-identical to
 * `paxini_grip/hf_sync.py::_episode_logical_state_sha256`.
 */
export async function computeEpisodeLogicalStateSha256(
  manifestEntry: Record<string, unknown>,
  episodeMeta: Record<string, unknown>,
): Promise<string> {
  const merged: Record<string, unknown> = {
    ...manifestEntry,
    ...episodeMeta,
  };
  const qcObj = merged.data_quality_status;
  const qcStatus =
    qcObj && typeof qcObj === "object"
      ? String((qcObj as Record<string, unknown>).status ?? "")
      : String(qcObj ?? "");

  const rawMeas =
    merged.raw_tactile_measurements &&
    typeof merged.raw_tactile_measurements === "object"
      ? (merged.raw_tactile_measurements as Record<string, unknown>)
      : {};

  const tactileSha = String(
    merged.raw_tactile_sha256 ||
      merged.content_sha256 ||
      rawMeas.raw_tactile_sha256 ||
      rawMeas.content_sha256 ||
      "",
  );

  const payload: Record<string, unknown> = {
    episode_id: String(merged.episode_id ?? ""),
    content_sha256: tactileSha,
    raw_tactile_sha256: tactileSha,
    source_provenance: String(merged.source_provenance ?? ""),
    original_source_provenance: String(merged.original_source_provenance ?? ""),
    source_specimen_id: String(merged.source_specimen_id ?? ""),
    ground_truth_label: merged.ground_truth_label ?? null,
    object_label: merged.object_label ?? null,
    verified_condition: merged.verified_condition ?? null,
    ground_truth_source: merged.ground_truth_source ?? null,
    ground_truth_status: merged.ground_truth_status ?? null,
    excluded_from_training: Boolean(merged.excluded_from_training ?? false),
    was_correction: Boolean(merged.was_correction ?? false),
    trust_tier: String(merged.trust_tier ?? "GOLD"),
    data_quality_status: qcStatus,
    corrected_at_utc: String(merged.corrected_at_utc ?? ""),
    undone_at_utc: String(merged.undone_at_utc ?? ""),
    invalidated_at_utc: String(merged.invalidated_at_utc ?? ""),
  };

  return sha256Hex(pyJsonDumpsSorted(payload));
}

function applyUndoneToCanonicalRecord(
  canonical: Record<string, unknown>,
  undoneAtUtc: string,
): Record<string, unknown> {
  const updated: Record<string, unknown> = {
    ...canonical,
    excluded_from_training: true,
    ground_truth_status: "undone",
    undone_at_utc: undoneAtUtc,
  };
  const elig = canonical.training_eligibility_by_task;
  if (elig && typeof elig === "object") {
    const newElig: Record<string, { eligible: boolean; reasons: string[] }> = {};
    for (const [taskName, val] of Object.entries(
      elig as Record<string, { eligible?: boolean; reasons?: string[] }>,
    )) {
      const reasons = Array.isArray(val?.reasons) ? [...val.reasons] : [];
      if (!reasons.includes("excluded_from_training")) {
        reasons.unshift("excluded_from_training");
      }
      if (!reasons.includes("ground_truth_status:undone")) {
        reasons.push("ground_truth_status:undone");
      }
      newElig[taskName] = { eligible: false, reasons };
    }
    updated.training_eligibility_by_task = newElig;
  }
  return updated;
}

/**
 * Pack a set of episode bundles into a single self-contained `paxini_factory_shift_v2` `.zip`.
 */
export async function packShiftArchive(params: {
  episodes: readonly BuiltEpisodeBundle[];
  shiftId: string;
  workerId: string;
  dateUtc?: string;
  mode?: string;
  packedAtUtc?: string;
}): Promise<PackedShiftArchive> {
  const { episodes, workerId } = params;
  if (episodes.length === 0) {
    throw new Error("Cannot pack an empty shift archive");
  }

  const safeShiftId = sanitizeShiftId(params.shiftId);
  const packedAtUtc = params.packedAtUtc ?? new Date().toISOString();
  const dateUtc = params.dateUtc ?? packedAtUtc.slice(0, 10);
  const mode = params.mode ?? "collect";

  // Group episodes by fingerTag (matching WorkerDatasetSink layout: `<finger_tag>/manifest.json`)
  const groups = new Map<string, BuiltEpisodeBundle[]>();
  for (const ep of episodes) {
    const list = groups.get(ep.fingerTag) ?? [];
    list.push(ep);
    groups.set(ep.fingerTag, list);
  }

  const files: Record<string, Uint8Array> = {};
  const episodeIds: string[] = [];
  const contentHashes: string[] = [];
  const rawTactileHashes: string[] = [];
  const episodeStateHashes: string[] = [];
  const sourceProvenanceCounts: Record<string, number> = {};
  const correctionFilesLines = new Map<string, string[]>();

  for (const tag of Array.from(groups.keys()).sort()) {
    const groupEps = groups.get(tag)!;
    const first = groupEps[0];
    const qualityCounts: Record<string, number> = {};
    let totalFrames = 0;
    const manifestEpisodes: Record<string, unknown>[] = [];
    const groupCorrectionLines: string[] = [];

    for (const ep of groupEps) {
      const metaCopy: Record<string, unknown> = { ...ep.metaJson };
      const entryCopy: Record<string, unknown> = { ...ep.manifestEntry };
      if (ep.undone) {
        const undoneAtUtc = ep.undoneAtUtc || packedAtUtc;
        metaCopy.ground_truth_status = "undone";
        metaCopy.excluded_from_training = true;
        metaCopy.undone_at_utc = undoneAtUtc;
        entryCopy.ground_truth_status = "undone";
        entryCopy.excluded_from_training = true;
        entryCopy.undone_at_utc = undoneAtUtc;

        if (
          metaCopy.worker_collection_record &&
          typeof metaCopy.worker_collection_record === "object"
        ) {
          const updatedCanon = applyUndoneToCanonicalRecord(
            metaCopy.worker_collection_record as Record<string, unknown>,
            undoneAtUtc,
          );
          metaCopy.worker_collection_record = updatedCanon;
          metaCopy.training_eligibility_by_task =
            updatedCanon.training_eligibility_by_task;
        }

        const corrIdDigest = await sha256Hex(
          `undo:${ep.episodeId}:${ep.rawTactileSha256}:${undoneAtUtc}`,
        );
        const tsCompact = undoneAtUtc
          .replace(/[-:]/g, "")
          .replace(/\.\d+Z$/, "Z")
          .slice(0, 15);
        const oldLabel =
          metaCopy.ground_truth_label ?? metaCopy.object_label ?? null;
        const corrRecord: Record<string, unknown> = {
          action: "undo",
          actor: String(metaCopy.operator_pseudonym ?? workerId ?? "web_worker"),
          content_sha256: ep.rawTactileSha256,
          correction_id: `corr_${tsCompact}_${corrIdDigest.slice(0, 8)}`,
          episode_id: ep.episodeId,
          new_label: null,
          old_label: oldLabel !== null ? String(oldLabel) : null,
          original_source_provenance: ep.sourceProvenance,
          physical_specimen_id: String(
            metaCopy.physical_specimen_id ?? metaCopy.sample_id ?? ep.episodeId,
          ),
          raw_tactile_sha256: ep.rawTactileSha256,
          reason: "worker_undo",
          schema: CORRECTION_AUDIT_SCHEMA,
          source_provenance: ep.sourceProvenance,
          supervisor_id: "",
          timestamp_utc: undoneAtUtc,
        };
        groupCorrectionLines.push(pyJsonDumpsSorted(corrRecord));
      }

      const npzArc = `${tag}/episodes/${ep.episodeId}.npz`;
      const metaArc = `${tag}/episodes/${ep.episodeId}_meta.json`;
      files[npzArc] = ep.npzBytes;
      files[metaArc] = strToU8(JSON.stringify(metaCopy, null, 2));

      const qcStr = String(entryCopy.data_quality_status ?? "GOLD");
      qualityCounts[qcStr] = (qualityCounts[qcStr] ?? 0) + 1;
      totalFrames += Number(entryCopy.n_frames ?? 0);
      manifestEpisodes.push(entryCopy);

      episodeIds.push(`${tag}/${ep.episodeId}`);
      contentHashes.push(ep.rawTactileSha256);
      rawTactileHashes.push(ep.rawTactileSha256);

      const prov = ep.sourceProvenance;
      sourceProvenanceCounts[prov] = (sourceProvenanceCounts[prov] ?? 0) + 1;

      const stateHash = await computeEpisodeLogicalStateSha256(
        entryCopy,
        metaCopy,
      );
      episodeStateHashes.push(stateHash);
    }

    if (groupCorrectionLines.length > 0) {
      const corrArc = `${tag}/corrections.jsonl`;
      files[corrArc] = strToU8(`${groupCorrectionLines.join("\n")}\n`);
      correctionFilesLines.set(corrArc, groupCorrectionLines);
    }

    const manifestPayload = {
      schema: MANIFEST_SCHEMA_VERSION,
      task: "worker_batch_ground_truth",
      finger_names: first.fingerNames,
      n_taxels_per_finger: first.nTaxelsPerFinger,
      episode_count: groupEps.length,
      total_frames: totalFrames,
      quality_counts: qualityCounts,
      updated_at_utc: packedAtUtc,
      episodes: manifestEpisodes,
    };
    files[`${tag}/manifest.json`] = strToU8(
      JSON.stringify(manifestPayload, null, 2),
    );
  }

  // Deterministic corrections_sha256 matching `paxini_grip/hf_sync.py::pack_shift_archive`
  let correctionsCount = 0;
  let correctionsSha256 = "";
  const sortedCorrPaths = Array.from(correctionFilesLines.keys()).sort(
    comparePathParts,
  );
  if (sortedCorrPaths.length > 0) {
    const corrParts: string[] = [];
    for (const relC of sortedCorrPaths) {
      const lines = correctionFilesLines.get(relC)!;
      correctionsCount += lines.length;
      corrParts.push(`${relC}\n${lines.join("\n")}\n`);
    }
    if (correctionsCount > 0) {
      correctionsSha256 = await sha256Hex(corrParts.join(""));
    }
  }

  // Deterministic shift_content_sha256 over sorted non-shift_meta entries
  const sortedNames = Object.keys(files).sort(comparePathParts);
  const fpLines: string[] = [];
  for (const arc of sortedNames) {
    const fileSha = await sha256Hex(files[arc]);
    fpLines.push(`${arc}:${fileSha}\n`);
  }
  const shiftContentSha256 = await sha256Hex(fpLines.join(""));

  const sortedProvCounts: Record<string, number> = {};
  for (const k of Object.keys(sourceProvenanceCounts).sort()) {
    sortedProvCounts[k] = sourceProvenanceCounts[k];
  }

  const shiftMeta: Record<string, unknown> = {
    schema: SHIFT_ARCHIVE_SCHEMA,
    packed_at_utc: packedAtUtc,
    worker_id: workerId || "web_worker",
    shift_id: safeShiftId,
    mode,
    collector_origin: "web_serial_collector",
    episode_count: episodes.length,
    episode_ids: episodeIds,
    content_hashes: contentHashes,
    raw_tactile_hashes: rawTactileHashes,
    source_provenance_counts: sortedProvCounts,
    episode_state_hashes: episodeStateHashes,
    corrections_count: correctionsCount,
    corrections_sha256: correctionsSha256,
    shift_content_sha256: shiftContentSha256,
    file_count: sortedNames.length,
  };

  files["shift_meta.json"] = strToU8(JSON.stringify(shiftMeta, null, 2));

  // Level 6 compression on outer shift zip (npz files are already compressed, json compresses nicely)
  const zipBytes = zipSync(files, { level: 6 });
  const zipSha256 = await sha256Hex(zipBytes);
  const remotePath = `shifts/${dateUtc}/${safeShiftId}.zip`;

  return {
    shiftId: safeShiftId,
    dateUtc,
    remotePath,
    zipBytes,
    zipSha256,
    shiftContentSha256,
    episodeIds: episodes.map((e) => e.episodeId),
    episodeCount: episodes.length,
    shiftMeta,
  };
}

/**
 * Split a shift's episodes into 1..K self-contained valid shift `.zip` archives,
 * each guaranteed to stay below `maxArchiveBytes` (default 3.5 MiB for Vercel Hobby's
 * ~4.5 MB serverless body limit).
 *
 * When all episodes fit in one archive, emits `<shiftId>.zip`.
 * When multiple parts are needed, emits `<shiftId>_part01.zip`, `<shiftId>_part02.zip`, ...
 * Every single part is a complete, valid `paxini_factory_shift_v2` archive ingestible
 * independently by Lightsail `deploy/paxini_data_sync.py` and `task_training.py`.
 */
export async function chunkEpisodesIntoShiftArchives(params: {
  episodes: readonly BuiltEpisodeBundle[];
  shiftId: string;
  workerId: string;
  dateUtc?: string;
  maxArchiveBytes?: number;
  packedAtUtc?: string;
}): Promise<PackedShiftArchive[]> {
  const { episodes, shiftId, workerId, dateUtc, packedAtUtc } = params;
  if (episodes.length === 0) return [];
  const maxBytes = params.maxArchiveBytes ?? DEFAULT_MAX_SHIFT_ARCHIVE_BYTES;

  // Estimate per-episode archive footprint conservatively (npz + json metadata overhead)
  const batches: BuiltEpisodeBundle[][] = [];
  let current: BuiltEpisodeBundle[] = [];
  let currentEstBytes = 4096; // manifest + shift_meta overhead

  for (const ep of episodes) {
    const epEst = ep.npzBytes.byteLength + 12_288;
    if (current.length > 0 && currentEstBytes + epEst > maxBytes) {
      batches.push(current);
      current = [ep];
      currentEstBytes = 4096 + epEst;
    } else {
      current.push(ep);
      currentEstBytes += epEst;
    }
  }
  if (current.length > 0) batches.push(current);

  // Pack each batch and verify exact compressed byte size; bisect recursively if any batch exceeds maxBytes
  const finalBatches: BuiltEpisodeBundle[][] = [];
  const queue = [...batches];
  while (queue.length > 0) {
    const batch = queue.shift()!;
    const probe = await packShiftArchive({
      episodes: batch,
      shiftId,
      workerId,
      dateUtc,
      packedAtUtc,
    });
    if (probe.zipBytes.byteLength <= maxBytes || batch.length === 1) {
      if (probe.zipBytes.byteLength > maxBytes) {
        throw new Error(
          `Single episode ${batch[0].episodeId} exceeds max archive size (${probe.zipBytes.byteLength} > ${maxBytes} bytes)`,
        );
      }
      finalBatches.push(batch);
    } else {
      const mid = Math.max(1, Math.floor(batch.length / 2));
      queue.unshift(batch.slice(mid));
      queue.unshift(batch.slice(0, mid));
    }
  }

  const results: PackedShiftArchive[] = [];
  const baseSafe = sanitizeShiftId(shiftId);
  for (let i = 0; i < finalBatches.length; i++) {
    const partShiftId =
      finalBatches.length === 1
        ? baseSafe
        : `${baseSafe}_part${String(i + 1).padStart(2, "0")}`;
    results.push(
      await packShiftArchive({
        episodes: finalBatches[i],
        shiftId: partShiftId,
        workerId,
        dateUtc,
        packedAtUtc,
      }),
    );
  }
  return results;
}
