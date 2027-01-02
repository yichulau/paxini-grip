/**
 * Loader & typed TypeScript wrapper for the Rerun 0.47.0 WASM RRD encoder
 * (`web/rrd-encoder-wasm`, compiled to `public/rerun/rrd_encoder_bg.wasm`).
 */

import initWasm, {
  initSync,
  RrdSession as WasmRrdSession,
} from "./wasm/paxini_rrd_encoder.js";
import type { FingerVisualPayload } from "./domeGeometry";

export const RERUN_PINNED_VERSION = "0.47.0" as const;
export const RRD_ENCODER_WASM_URL = "/rerun/rrd_encoder_bg.wasm";

export interface WorkerBlueprintInput {
  app_title: string;
  instruction_title: string;
  tactile_title: string;
  worker_title: string;
  force_title: string;
  fingers: Array<{ name: string; slug: string }>;
  control_keys: string[];
  language_keys: string[];
  language_selection?: boolean;
  banner?: boolean;
}

export interface RrdEncoderSession {
  encodeSessionInit(): Uint8Array;
  encodeWorkerBlueprint(config: WorkerBlueprintInput): Uint8Array;
  encodeSeriesLinesStatic(
    entityPath: string,
    name: string,
    rgb: readonly [number, number, number],
    width: number,
  ): Uint8Array;
  encodeShellPoints3DStatic(
    entityPath: string,
    positionsFlat: Float32Array,
    rgb: readonly [number, number, number],
    radius: number,
  ): Uint8Array;
  encodeClearStatic(entityPath: string): Uint8Array;
  encodeImageStatic(
    entityPath: string,
    width: number,
    height: number,
    rgba: Uint8Array,
  ): Uint8Array;
  encodeImage(
    entityPath: string,
    timeS: number,
    width: number,
    height: number,
    rgba: Uint8Array,
  ): Uint8Array;
  encodeTextDocument(entityPath: string, timeS: number, markdown: string): Uint8Array;
  encodeTactileFrame(timeS: number, fingers: FingerVisualPayload[]): Uint8Array;
  free(): void;
}

let initialized = false;
let initPromise: Promise<void> | null = null;

/**
 * Initialize the WASM encoder in the browser (fetches `/rerun/rrd_encoder_bg.wasm`).
 * Safe to call multiple times; concurrent callers share a single promise.
 */
export async function ensureRrdEncoderReady(
  wasmUrl: string = RRD_ENCODER_WASM_URL,
): Promise<void> {
  if (initialized) return;
  if (!initPromise) {
    initPromise = (async () => {
      await initWasm({ module_or_path: wasmUrl });
      initialized = true;
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  return initPromise;
}

/**
 * Synchronously initialize the WASM encoder from pre-loaded bytes (Node/Vitest).
 */
export function initRrdEncoderFromBytes(wasmBytes: BufferSource): void {
  if (initialized) return;
  initSync({ module: wasmBytes });
  initialized = true;
}

/**
 * Create a typed RRD encoder session for a `(appId, recordingId)` pair.
 * Requires `ensureRrdEncoderReady()` or `initRrdEncoderFromBytes()` first.
 */
export function createRrdSession(
  appId: string,
  recordingId: string,
): RrdEncoderSession {
  if (!initialized) {
    throw new Error(
      "RrdSession requested before WASM encoder was initialized. Call ensureRrdEncoderReady() first.",
    );
  }
  const inner = new WasmRrdSession(appId, recordingId);
  return {
    encodeSessionInit: () => inner.encodeSessionInit(),
    encodeWorkerBlueprint: (config) =>
      inner.encodeWorkerBlueprint(JSON.stringify(config)),
    encodeSeriesLinesStatic: (entityPath, name, rgb, width) =>
      inner.encodeSeriesLinesStatic(entityPath, name, rgb[0], rgb[1], rgb[2], width),
    encodeShellPoints3DStatic: (entityPath, positionsFlat, rgb, radius) =>
      inner.encodeShellPoints3DStatic(
        entityPath,
        positionsFlat,
        rgb[0],
        rgb[1],
        rgb[2],
        radius,
      ),
    encodeClearStatic: (entityPath) => inner.encodeClearStatic(entityPath),
    encodeImageStatic: (entityPath, width, height, rgba) =>
      inner.encodeImageStatic(entityPath, width, height, rgba),
    encodeImage: (entityPath, timeS, width, height, rgba) =>
      inner.encodeImage(entityPath, timeS, width, height, rgba),
    encodeTextDocument: (entityPath, timeS, markdown) =>
      inner.encodeTextDocument(entityPath, timeS, markdown),
    encodeTactileFrame: (timeS, fingers) =>
      inner.encodeTactileFrame(timeS, JSON.stringify(fingers)),
    free: () => inner.free(),
  };
}
