/**
 * Pure TypeScript NumPy `.npy` (format v1.0) and compressed `.npz` writer.
 *
 * Produces byte-exact archives readable by `numpy.load(...)` on Lightsail and
 * desktop Python without any native or WASM dependencies.
 */

import { zipSync } from "fflate";

export type NpyDtype = "<f8" | "<f4" | "<i2" | "|i1";

export type NpyTypedArray =
  | Float64Array
  | Float32Array
  | Int16Array
  | Int8Array;

function formatPythonShapeTuple(shape: readonly number[]): string {
  if (shape.length === 0) return "()";
  if (shape.length === 1) return `(${shape[0]},)`;
  return `(${shape.join(", ")})`;
}

/**
 * Encode a typed array and shape into a standard NumPy `.npy` v1.0 binary buffer.
 */
export function encodeNpy(
  data: NpyTypedArray,
  shape: readonly number[],
  descr: NpyDtype,
): Uint8Array {
  const expectedElements = shape.reduce((acc, dim) => acc * dim, 1);
  if (data.length !== expectedElements) {
    throw new Error(
      `encodeNpy shape mismatch: shape ${formatPythonShapeTuple(shape)} expects ${expectedElements} elements, got ${data.length}`,
    );
  }

  const headerBase = `{'descr': '${descr}', 'fortran_order': False, 'shape': ${formatPythonShapeTuple(shape)}, }`;
  // Preamble = 6 (magic) + 2 (version) + 2 (uint16 headerLen) = 10 bytes
  const preambleLen = 10;
  const minTotalHeader = preambleLen + headerBase.length + 1; // +1 for '\n'
  const paddedTotalHeader = Math.ceil(minTotalHeader / 64) * 64;
  const headerLen = paddedTotalHeader - preambleLen;
  const padSpaces = headerLen - headerBase.length - 1;
  const headerStr = headerBase + " ".repeat(padSpaces) + "\n";

  const dataBytes = new Uint8Array(
    data.buffer,
    data.byteOffset,
    data.byteLength,
  );
  const out = new Uint8Array(paddedTotalHeader + dataBytes.byteLength);

  // Magic: \x93NUMPY
  out[0] = 0x93;
  out[1] = 0x4e; // N
  out[2] = 0x55; // U
  out[3] = 0x4d; // M
  out[4] = 0x50; // P
  out[5] = 0x59; // Y
  // Version 1.0
  out[6] = 0x01;
  out[7] = 0x00;
  // Header length (uint16 LE)
  out[8] = headerLen & 0xff;
  out[9] = (headerLen >> 8) & 0xff;

  for (let i = 0; i < headerStr.length; i++) {
    out[preambleLen + i] = headerStr.charCodeAt(i);
  }

  // Copy little-endian typed array bytes directly (JS TypedArrays on LE CPUs match <f8/<f4/<i2)
  out.set(dataBytes, paddedTotalHeader);
  return out;
}

export interface EpisodeNpzInput {
  timestampsS: readonly number[];
  tactileTaxelsLsb: readonly (readonly (readonly (readonly [number, number, number])[])[])[]; // [T][F][N][3]
  resultantWrenchN: readonly (readonly (readonly [number, number, number])[])[]; // [T][F][3]
  contactMetrics: readonly (readonly (readonly [number, number, number])[])[]; // [T][F][3]
  phaseLabels: Int8Array; // [T]
  nFingers: number;
  nTaxels: number;
}

/**
 * Pack a single episode into a compressed `.npz` matching `VisuoTactileDatasetRecorder`.
 * Keys:
 *   - `timestamps_s`     : (T,) float64
 *   - `tactile_taxels`   : (T, F, N_taxels, 3) int16
 *   - `resultant_wrench` : (T, F, 3) float32
 *   - `contact_metrics`  : (T, F, 3) float32
 *   - `aruco_uv`         : (T, F, 2) float32 (NaN)
 *   - `phase_labels`     : (T,) int8
 */
export function buildEpisodeNpz(input: EpisodeNpzInput): Uint8Array {
  const T = input.timestampsS.length;
  const F = input.nFingers;
  const N = input.nTaxels;
  if (T === 0 || F === 0) {
    throw new Error("Cannot build .npz for empty episode");
  }

  const tsArr = new Float64Array(T);
  const t0 = input.timestampsS[0] ?? 0;
  for (let t = 0; t < T; t++) {
    tsArr[t] = (input.timestampsS[t] ?? 0) - t0;
  }

  const taxArr = new Int16Array(T * F * N * 3);
  for (let t = 0; t < T; t++) {
    const tRow = input.tactileTaxelsLsb[t];
    for (let f = 0; f < F; f++) {
      const fRow = tRow?.[f];
      const baseF = (t * F + f) * N * 3;
      if (!fRow) continue;
      const limit = Math.min(N, fRow.length);
      for (let i = 0; i < limit; i++) {
        const pt = fRow[i];
        taxArr[baseF + i * 3] = Math.trunc(pt[0]);
        taxArr[baseF + i * 3 + 1] = Math.trunc(pt[1]);
        taxArr[baseF + i * 3 + 2] = Math.trunc(pt[2]);
      }
    }
  }

  const wrenchArr = new Float32Array(T * F * 3);
  const metricsArr = new Float32Array(T * F * 3);
  for (let t = 0; t < T; t++) {
    const wRow = input.resultantWrenchN[t];
    const mRow = input.contactMetrics[t];
    for (let f = 0; f < F; f++) {
      const idx = (t * F + f) * 3;
      const w = wRow?.[f];
      if (w) {
        wrenchArr[idx] = w[0];
        wrenchArr[idx + 1] = w[1];
        wrenchArr[idx + 2] = w[2];
      }
      const m = mRow?.[f];
      if (m) {
        metricsArr[idx] = m[0];
        metricsArr[idx + 1] = m[1];
        metricsArr[idx + 2] = m[2];
      }
    }
  }

  const arucoArr = new Float32Array(T * F * 2);
  arucoArr.fill(Number.NaN);

  const phaseArr =
    input.phaseLabels.length === T
      ? input.phaseLabels
      : new Int8Array(T);

  return zipSync(
    {
      "timestamps_s.npy": encodeNpy(tsArr, [T], "<f8"),
      "tactile_taxels.npy": encodeNpy(taxArr, [T, F, N, 3], "<i2"),
      "resultant_wrench.npy": encodeNpy(wrenchArr, [T, F, 3], "<f4"),
      "contact_metrics.npy": encodeNpy(metricsArr, [T, F, 3], "<f4"),
      "aruco_uv.npy": encodeNpy(arucoArr, [T, F, 2], "<f4"),
      "phase_labels.npy": encodeNpy(phaseArr, [T], "|i1"),
    },
    { level: 6 },
  );
}
