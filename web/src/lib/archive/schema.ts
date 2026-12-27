/**
 * Canonical Schema v2.0.0 Worker Collection Metadata Builder & Task Vocabularies.
 *
 * Produces `_meta.json` and `manifest.json` entries accepted directly by:
 *   - `deploy/paxini_data_sync.py` (`_inspect_zip`, `run_data_sync`)
 *   - `paxini_grip/task_training.py` (`load_task_samples_from_dataset_dirs`, `train_and_evaluate_task`)
 *   - `paxini_grip/worker_collection_schema.py` (`validate_worker_collection_record`)
 */

import type { CapturedPinch } from "../capture/pinchCapture";
import { segmentationToMetadata } from "../capture/pinchCapture";
import type { CalibrationSnapshot } from "../capture/calibration";
import { buildEpisodeNpz } from "./npy";
import {
  computeActiveContactTactileSha256,
  computeRawTactileSha256,
  sha256Hex,
} from "./tactileHash";

export const WORKER_COLLECTION_SCHEMA_ID = "paxini_worker_collection_v2";
export const WORKER_COLLECTION_SCHEMA_VERSION = "2.0.0";
export const EPISODE_SCHEMA_VERSION = "paxini_episode_v2";
export const MANIFEST_SCHEMA_VERSION = "paxini_visuo_tactile_v2";
export const SHIFT_ARCHIVE_SCHEMA = "paxini_factory_shift_v2";
export const WEB_COLLECTOR_SOFTWARE_VERSION = "paxini_web_collector_0.1.0";

export type TaskName =
  | "freshness"
  | "product_identity"
  | "proofing_condition"
  | "texture_firmness";

export type FreshnessLabel = "verified_fresh" | "verified_stale";
export type ProofingLabel =
  | "verified_underproofed"
  | "verified_overproofed"
  | "verified_normal_proof";
export type FirmnessLabel = "verified_soft" | "verified_firm";

export const FRESHNESS_LABELS: readonly FreshnessLabel[] = [
  "verified_fresh",
  "verified_stale",
] as const;

export const PROOFING_CONDITION_LABELS: readonly ProofingLabel[] = [
  "verified_underproofed",
  "verified_overproofed",
  "verified_normal_proof",
] as const;

export const TEXTURE_FIRMNESS_LABELS: readonly FirmnessLabel[] = [
  "verified_soft",
  "verified_firm",
] as const;

export const ALL_CONDITION_LABELS = new Set<string>([
  ...FRESHNESS_LABELS,
  ...PROOFING_CONDITION_LABELS,
  ...TEXTURE_FIRMNESS_LABELS,
]);

export const KNOWN_PRODUCT_IDENTITIES: readonly string[] = [
  "white_sandwich_bread",
  "wholemeal_sandwich_bread",
  "brioche_bun",
  "burger_bun",
  "baguette",
  "banh_mi",
  "sourdough_loaf",
  "ciabatta",
  "dinner_roll",
  "croissant",
  "toast",
  "flaky_croissant",
  "fresh_soft_bun",
  "stale_baguette",
  "pretzel",
  "raw_dough",
  "fake_foam",
  "water_bottle",
] as const;

export const VALID_LABEL_SOURCES = new Set<string>([
  "human_worker_verified",
  "qa_supervisor",
  "independent_batch_verification",
  "supervisor_verification",
  "lab_reference_test",
  "preassigned_task_schedule",
  "human_confirmed",
  "human_corrected",
  "labeled_collection",
  "expert_audit",
  "qa_ground_truth",
]);

export const FORBIDDEN_LABEL_SOURCES = new Set<string>([
  "model_prediction",
  "model_predictions",
  "model",
  "model_output",
  "model_inferred",
  "prediction",
  "predicted",
  "inferred",
  "inferred_label",
  "inferred_from_model",
  "inferred_from_product",
  "self_training",
  "self_label",
  "pseudo_label",
  "pseudolabel",
  "auto_label",
  "auto_model",
  "online_learning",
  "classifier_output",
]);

export const NON_PHYSICAL_PROVENANCES = new Set<string>([
  "recorded_replay",
  "derived",
  "augmented",
  "synthetic_fixture",
]);

const PSEUDONYM_RE = /^[A-Za-z][A-Za-z0-9_-]{1,63}$/;
const SLUG_RE = /^[a-z][a-z0-9_]{0,63}$/;

export function normalizeSlug(text: string): string {
  return text
    .trim()
    .toLowerCase()
    .replace(/[^0-9a-zA-Z]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

export function normalizeOptionalLabel(value?: string | null): string | null {
  if (!value) return null;
  const s = normalizeSlug(value);
  if (
    !s ||
    s === "none" ||
    s === "null" ||
    s === "unknown" ||
    s === "unlabelled" ||
    s === "unlabeled" ||
    s === "unspecified"
  ) {
    return null;
  }
  return s;
}

export async function pseudonymizeIdentifier(
  rawId: string | undefined | null,
  namespace: "op" | "dev",
): Promise<string> {
  const clean = (rawId ?? "").trim();
  if (!clean) return `${namespace}_unknown`;
  // Already pseudonymized token?
  if (
    clean.startsWith(`${namespace}_`) &&
    PSEUDONYM_RE.test(clean) &&
    !clean.includes("@")
  ) {
    return clean;
  }
  const digest = await sha256Hex(`${namespace}:${clean}`);
  return `${namespace}_${digest.slice(0, 16)}`;
}

export function fingerTagForNames(fingerNames: readonly string[]): string {
  const tag = fingerNames
    .map((f) => f.toLowerCase().replace(/-/g, "").replace(/[^a-z0-9]/g, ""))
    .filter(Boolean)
    .join("_");
  return tag || "glove";
}

export interface CollectionLabelSelection {
  task: TaskName;
  freshness: FreshnessLabel | null;
  productIdentity: string | null;
  proofingCondition?: ProofingLabel | null;
  textureFirmness?: FirmnessLabel | null;
  batchId: string;
  specimenId: string;
  labelSource?: string;
  operatorId?: string;
  deviceId?: string;
  siteId?: string;
}

export interface BuiltEpisodeBundle {
  episodeId: string;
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
  recordedAtUtc: string;
  shiftId: string;
  undone: boolean;
  undoneAtUtc?: string | null;
}

export function validateCollectionSelection(
  selection: CollectionLabelSelection,
): {
  freshness: FreshnessLabel | null;
  productIdentity: string | null;
  proofingCondition: ProofingLabel | null;
  textureFirmness: FirmnessLabel | null;
  labelSource: string;
  primaryGroundTruthLabel: string | null;
} {
  const labelSourceRaw = normalizeSlug(
    selection.labelSource || "independent_batch_verification",
  );
  if (
    FORBIDDEN_LABEL_SOURCES.has(labelSourceRaw) ||
    labelSourceRaw.startsWith("model_") ||
    labelSourceRaw.startsWith("inferred")
  ) {
    throw new Error(
      `Forbidden label_source=${selection.labelSource}: model predictions can never be ground truth`,
    );
  }
  const labelSource = VALID_LABEL_SOURCES.has(labelSourceRaw)
    ? labelSourceRaw
    : "independent_batch_verification";

  const freshness = selection.freshness ?? null;
  if (freshness !== null && !FRESHNESS_LABELS.includes(freshness)) {
    throw new Error(`Invalid freshness label: ${freshness}`);
  }

  const productIdentity = normalizeOptionalLabel(selection.productIdentity);
  if (productIdentity !== null) {
    if (!SLUG_RE.test(productIdentity)) {
      throw new Error(`Invalid product_identity slug: ${productIdentity}`);
    }
    if (ALL_CONDITION_LABELS.has(productIdentity)) {
      throw new Error(
        `product_identity cannot use condition label ${productIdentity}`,
      );
    }
  }

  const proofingCondition = selection.proofingCondition ?? null;
  const textureFirmness = selection.textureFirmness ?? null;

  const primaryGroundTruthLabel =
    selection.task === "freshness"
      ? freshness ?? productIdentity
      : selection.task === "product_identity"
        ? productIdentity ?? freshness
        : selection.task === "proofing_condition"
          ? proofingCondition
          : textureFirmness;

  return {
    freshness,
    productIdentity,
    proofingCondition,
    textureFirmness,
    labelSource: primaryGroundTruthLabel ? labelSource : "unlabelled",
    primaryGroundTruthLabel,
  };
}

/**
 * Build a complete, schema-v2.0.0 compliant `.npz` + `_meta.json` + manifest entry
 * from a captured pinch and worker label selection.
 */
export async function buildEpisodeBundle(params: {
  pinch: CapturedPinch;
  selection: CollectionLabelSelection;
  calibration?: CalibrationSnapshot | null;
  firmwareVersion?: string;
  shiftId: string;
  episodeSeq: number;
  recordedAtUtc?: string;
}): Promise<BuiltEpisodeBundle> {
  const { pinch, selection, calibration, shiftId, episodeSeq } = params;
  const validated = validateCollectionSelection(selection);
  const nowIso = params.recordedAtUtc ?? new Date().toISOString();
  const tsCompact = nowIso
    .replace(/[-:]/g, "")
    .replace(/\.\d+Z$/, "Z");
  const randHex = Array.from(
    globalThis.crypto.getRandomValues(new Uint8Array(4)),
    (b) => b.toString(16).padStart(2, "0"),
  ).join("");
  const episodeId = `ep_${String(episodeSeq).padStart(4, "0")}_${tsCompact}_${randHex}`;

  const nFingers = pinch.fingerNames.length;
  const nTaxels = pinch.nTaxelsPerFinger;
  const fingerTag = fingerTagForNames(pinch.fingerNames);

  const npzBytes = buildEpisodeNpz({
    timestampsS: pinch.timestampsS,
    tactileTaxelsLsb: pinch.rawTaxelsLsb,
    resultantWrenchN: pinch.rawWrenchN,
    contactMetrics: pinch.contactMetrics,
    phaseLabels: pinch.segmentation.phaseLabels,
    nFingers,
    nTaxels,
  });

  const rawTactileSha256 = await computeRawTactileSha256(
    pinch.rawTaxelsLsb,
    pinch.rawWrenchN,
    nFingers,
    nTaxels,
  );
  const activeContactTactileSha256 = await computeActiveContactTactileSha256(
    pinch.rawTaxelsLsb,
    pinch.rawWrenchN,
    nFingers,
    nTaxels,
  );

  const operatorPseudonym = await pseudonymizeIdentifier(
    selection.operatorId || "web_operator",
    "op",
  );
  const devicePseudonym = await pseudonymizeIdentifier(
    selection.deviceId || "web_serial_glove",
    "dev",
  );

  const isMock = Boolean(pinch.isMock || pinch.sourceProvenance !== "original_physical");
  const sourceProvenance: "original_physical" | "synthetic_fixture" = isMock
    ? "synthetic_fixture"
    : "original_physical";

  const batchId =
    selection.batchId.trim() || `batch_${nowIso.slice(0, 10)}`;
  const physicalSpecimenId =
    selection.specimenId.trim() || `${batchId}-S${String(episodeSeq).padStart(4, "0")}`;

  const npzRel = `episodes/${episodeId}.npz`;
  const metaRel = `episodes/${episodeId}_meta.json`;
  const tLen = pinch.timestampsS.length;
  const durS =
    tLen >= 2 ? pinch.timestampsS[tLen - 1] - pinch.timestampsS[0] : 0;
  const sampleRateHz = durS > 1e-4 ? (tLen - 1) / durS : 0;

  const calValid = calibration ? calibration.calibrationValid : pinch.calibrationValid;
  const deadFingerFlags: Record<string, boolean> = {};
  for (const name of pinch.fingerNames) {
    deadFingerFlags[name] = pinch.sensorFaults.includes(name);
  }
  const calibrationAndSensorHealth = {
    calibration_id: calibration?.calibrationId ?? pinch.calibrationId ?? "cal_web_v1",
    calibration_timestamp: calibration?.calibrationTimestamp ?? nowIso,
    tare_offset: calibration?.tareOffsetsN ?? {},
    dead_finger_flags: deadFingerFlags,
    active_taxel_count: nFingers * nTaxels,
    firmware_version: params.firmwareVersion || "unknown",
    driver_version: WEB_COLLECTOR_SOFTWARE_VERSION,
    calibration_valid: calValid,
    sensor_faults: [...pinch.sensorFaults],
  };

  const missingLabelIndicators = {
    product_identity: validated.productIdentity === null,
    freshness: validated.freshness === null,
    proofing_condition: validated.proofingCondition === null,
    texture_firmness: validated.textureFirmness === null,
    physical_properties: true,
  };

  const qcOk = !isMock && pinch.quality.accepted && validated.primaryGroundTruthLabel !== null;
  const qcStatus = isMock
    ? "REJECTED"
    : !pinch.quality.accepted
      ? "REJECTED"
      : validated.primaryGroundTruthLabel === null
        ? "UNLABELLED"
        : "GOLD";
  const qcReasons: string[] = [];
  if (isMock) qcReasons.push("synthetic_mock_demo");
  if (pinch.quality.rejectReasonKey) qcReasons.push(pinch.quality.rejectReasonKey);

  const commonBlockers: string[] = [];
  if (isMock) commonBlockers.push("ineligible_provenance:non_physical_provenance:synthetic_fixture");
  if (!calValid) commonBlockers.push("invalid_calibration");
  if (qcStatus !== "GOLD") commonBlockers.push(`qc_status:${qcStatus}`);
  if (validated.labelSource === "unlabelled") commonBlockers.push("unlabelled_source");

  const makeTaskElig = (fieldName: string, val: string | null) => {
    const reasons = [...commonBlockers];
    if (val === null) reasons.push(`missing_label:${fieldName}`);
    return { eligible: reasons.length === 0, reasons };
  };

  const trainingEligibilityByTask = {
    product_identity: makeTaskElig("product_identity", validated.productIdentity),
    freshness: makeTaskElig("freshness", validated.freshness),
    proofing_condition: makeTaskElig("proofing_condition", validated.proofingCondition),
    texture_firmness: makeTaskElig("texture_firmness", validated.textureFirmness),
  };

  const provenanceBlock = {
    source_provenance: sourceProvenance,
    original_source_provenance: sourceProvenance,
    raw_tactile_sha256: rawTactileSha256,
    active_contact_tactile_sha256: activeContactTactileSha256,
    source_specimen_id: null,
    collector_origin: "web_serial_collector",
  };

  const rawTactileMeasurements = {
    npz_file: npzRel,
    taxels_shape: [tLen, nFingers, nTaxels, 3],
    taxels_dtype: "int16",
    wrench_shape: [tLen, nFingers, 3],
    wrench_dtype: "float32",
    content_sha256: rawTactileSha256,
    raw_tactile_sha256: rawTactileSha256,
    active_contact_tactile_sha256: activeContactTactileSha256,
    native_full_stream_preserved: true,
    six_phase_segmentation: segmentationToMetadata(pinch.segmentation),
  };

  const dataQualityStatus = {
    status: qcStatus,
    reason_codes: qcReasons,
    retention_bucket: "episodes",
    retention_days: 365,
    training_eligible: qcOk,
    diagnostics: {},
  };

  const canonicalRecord = {
    schema: WORKER_COLLECTION_SCHEMA_ID,
    schema_version: WORKER_COLLECTION_SCHEMA_VERSION,
    physical_specimen_id: physicalSpecimenId,
    original_recording_id: episodeId,
    product_identity: validated.productIdentity,
    freshness: validated.freshness,
    proofing_condition: validated.proofingCondition,
    texture_firmness: validated.textureFirmness,
    physical_properties: {},
    batch_id: batchId,
    operator_pseudonym: operatorPseudonym,
    device_pseudonym: devicePseudonym,
    provenance: provenanceBlock,
    raw_tactile_measurements: rawTactileMeasurements,
    calibration_and_sensor_health: calibrationAndSensorHealth,
    label_source: validated.labelSource,
    label_corrections: [],
    missing_label_indicators: missingLabelIndicators,
    training_eligibility_by_task: trainingEligibilityByTask,
    recorded_at_utc: nowIso,
    data_quality_status: dataQualityStatus,
    excluded_from_training: isMock,
    ground_truth_status: null,
    source_provenance: sourceProvenance,
    original_source_provenance: sourceProvenance,
    raw_tactile_sha256: rawTactileSha256,
    active_contact_tactile_sha256: activeContactTactileSha256,
  };

  const metaJson: Record<string, unknown> = {
    schema: EPISODE_SCHEMA_VERSION,
    schema_version: WORKER_COLLECTION_SCHEMA_VERSION,
    episode_id: episodeId,
    original_recording_id: episodeId,
    timestamp: nowIso,
    recorded_at_utc: nowIso,
    device_id: devicePseudonym,
    operator_id: operatorPseudonym,
    device_pseudonym: devicePseudonym,
    operator_pseudonym: operatorPseudonym,
    session_id: shiftId,
    site_id: selection.siteId?.trim() || "web_collector",
    product_id: validated.productIdentity ?? "unspecified",
    product_identity: validated.productIdentity,
    freshness: validated.freshness,
    verified_condition: validated.freshness,
    proofing_condition: validated.proofingCondition,
    texture_firmness: validated.textureFirmness,
    physical_properties: {},
    batch_id: batchId,
    physical_specimen_id: physicalSpecimenId,
    sample_id: physicalSpecimenId,
    specimen_id: physicalSpecimenId,
    ground_truth_label: validated.primaryGroundTruthLabel,
    ground_truth_source: validated.labelSource,
    label_source: validated.labelSource,
    label_provenance: validated.labelSource,
    object_label: validated.primaryGroundTruthLabel ?? "unlabelled",
    glove_configuration: {
      hardware: "paxini_gen4",
      n_fingers: nFingers,
      n_taxels_per_finger: nTaxels,
      total_taxels: nFingers * nTaxels,
      axes_per_taxel: 3,
      nominal_rate_hz: 91.0,
    },
    finger_configuration: {
      finger_names: [...pinch.fingerNames],
      n_fingers: nFingers,
      taxels_per_finger: Object.fromEntries(
        pinch.fingerNames.map((n) => [n, nTaxels]),
      ),
    },
    calibration_version: calibrationAndSensorHealth.calibration_id,
    calibration_and_sensor_health: calibrationAndSensorHealth,
    software_version: WEB_COLLECTOR_SOFTWARE_VERSION,
    model_version: "collection_only_none",
    collector_origin: "web_serial_collector",
    pilot_collection: true,
    collection_only: true,
    raw_tactile_measurements: rawTactileMeasurements,
    sampling_timestamps: {
      npz_key: "timestamps_s",
      n_frames: tLen,
      duration_s: Math.round(durS * 10000) / 10000,
      sample_rate_hz: Math.round(sampleRateHz * 100) / 100,
    },
    derived_features: {
      peak_fz_n: pinch.quality.peakFzN,
      duration_s: pinch.quality.durationS,
      contact_duration_s: pinch.quality.contactDurationS,
      crackle_drops: pinch.quality.crackleDrops,
      max_shear_n: pinch.quality.maxShearN,
      max_area_mm2: pinch.quality.maxAreaMm2,
      max_peak_kpa: pinch.quality.maxPeakKpa,
    },
    prediction: null,
    confidence: null,
    data_quality_status: dataQualityStatus,
    synchronisation_status: {
      state: "pending",
      content_sha256: rawTactileSha256,
      synced_at_utc: null,
      remote_path: null,
      attempts: 0,
    },
    trust_tier: qcStatus === "GOLD" ? "GOLD" : "UNVERIFIED",
    finger_names: [...pinch.fingerNames],
    n_taxels_per_finger: nTaxels,
    n_frames: tLen,
    duration_s: Math.round(durS * 10000) / 10000,
    sample_rate_hz: Math.round(sampleRateHz * 10) / 10,
    npz_file: npzRel,
    meta_file: metaRel,
    content_sha256: rawTactileSha256,
    raw_tactile_sha256: rawTactileSha256,
    active_contact_tactile_sha256: activeContactTactileSha256,
    source_provenance: sourceProvenance,
    original_source_provenance: sourceProvenance,
    source_specimen_id: null,
    provenance: provenanceBlock,
    label_corrections: [],
    missing_label_indicators: missingLabelIndicators,
    training_eligibility_by_task: trainingEligibilityByTask,
    excluded_from_training: isMock,
    is_mock: isMock,
    camera_enabled: false,
    task: "worker_batch_ground_truth",
    worker_collection_record: canonicalRecord,
  };

  const manifestEntry: Record<string, unknown> = {
    episode_id: episodeId,
    object_label: validated.primaryGroundTruthLabel ?? "unlabelled",
    ground_truth_label: validated.primaryGroundTruthLabel,
    ground_truth_source: validated.labelSource,
    data_quality_status: qcStatus,
    qc_reason_codes: qcReasons,
    retention_bucket: "episodes",
    n_frames: tLen,
    duration_s: Math.round(durS * 10000) / 10000,
    aruco_tracked: false,
    npz_file: npzRel,
    meta_file: metaRel,
    content_sha256: rawTactileSha256,
    raw_tactile_sha256: rawTactileSha256,
    active_contact_tactile_sha256: activeContactTactileSha256,
    source_provenance: sourceProvenance,
    original_source_provenance: sourceProvenance,
    synchronisation_status: "pending",
    sample_id: physicalSpecimenId,
    physical_specimen_id: physicalSpecimenId,
    specimen_id: physicalSpecimenId,
    batch_id: batchId,
    product_id: validated.productIdentity ?? "unspecified",
    product_identity: validated.productIdentity,
    freshness: validated.freshness,
    verified_condition: validated.freshness,
    label_provenance: validated.labelSource,
    device_id: devicePseudonym,
    operator_id: operatorPseudonym,
    session_id: shiftId,
    trust_tier: qcStatus === "GOLD" ? "GOLD" : "UNVERIFIED",
    excluded_from_training: isMock,
    is_mock: isMock,
  };

  return {
    episodeId,
    fingerTag,
    fingerNames: [...pinch.fingerNames],
    nTaxelsPerFinger: nTaxels,
    npzBytes,
    metaJson,
    manifestEntry,
    rawTactileSha256,
    activeContactTactileSha256,
    isMock,
    sourceProvenance,
    recordedAtUtc: nowIso,
    shiftId,
    undone: false,
  };
}
