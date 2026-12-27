/* tslint:disable */
/* eslint-disable */

export class RrdSession {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Encode static `Clear::flat()` for retiring a clicked control tile entity path.
     */
    encodeClearStatic(entity_path: string): Uint8Array;
    /**
     * Encode a static RGBA `Image` (used for clickable Worker Mode control & language tiles).
     */
    encodeImageStatic(entity_path: string, width: number, height: number, rgba: Uint8Array | number[]): Uint8Array;
    /**
     * Encode a temporal RGBA `Image` (used for the Worker Mode instruction banner).
     */
    encodeImage(entity_path: string, time_s: number, width: number, height: number, rgba: Uint8Array | number[]): Uint8Array;
    /**
     * Encode static `SeriesLines` styling for a signal trace (e.g. `signals/fz/thumb_tip`).
     */
    encodeSeriesLinesStatic(entity_path: string, name: string, r: number, g: number, b: number, width: number): Uint8Array;
    /**
     * Encode the initial `SetStoreInfo` message for the recording store.
     */
    encodeSessionInit(): Uint8Array;
    /**
     * Encode static fingertip 3D dome shell (`Points3D`).
     */
    encodeShellPoints3DStatic(entity_path: string, positions_flat: Float32Array | number[], r: number, g: number, b: number, radius: number): Uint8Array;
    /**
     * Encode a complete multi-finger tactile frame (`Points3D`, `Arrows3D`, `Scalars` for Fz/Shear/Area)
     * in a single `.rrd` byte packet for minimal bridge overhead.
     */
    encodeTactileFrame(time_s: number, fingers_json: string): Uint8Array;
    /**
     * Encode a Markdown `TextDocument` (used for `worker/status` and `worker/instruction`).
     */
    encodeTextDocument(entity_path: string, time_s: number, markdown: string): Uint8Array;
    /**
     * Encode the Worker Mode Rerun Blueprint (matching `paxini_grip/rerun_ui.py::build_worker_mode_blueprint`).
     */
    encodeWorkerBlueprint(config_json: string): Uint8Array;
    constructor(app_id: string, recording_id: string);
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_rrdsession_free: (a: number, b: number) => void;
    readonly rrdsession_encodeClearStatic: (a: number, b: number, c: number) => [number, number, number, number];
    readonly rrdsession_encodeImage: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly rrdsession_encodeImageStatic: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly rrdsession_encodeSeriesLinesStatic: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly rrdsession_encodeSessionInit: (a: number) => [number, number, number, number];
    readonly rrdsession_encodeShellPoints3DStatic: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number, number];
    readonly rrdsession_encodeTactileFrame: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly rrdsession_encodeTextDocument: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number, number];
    readonly rrdsession_encodeWorkerBlueprint: (a: number, b: number, c: number) => [number, number, number, number];
    readonly rrdsession_new: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
