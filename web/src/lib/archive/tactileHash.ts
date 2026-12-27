/**
 * Canonical SHA-256 hashing utilities matching `paxini_grip/episode_qc.py`
 * byte-for-byte (`compute_raw_tactile_sha256` and `compute_active_contact_tactile_sha256`).
 */

import { isFingertipContact } from "../capture/contact";
import type { ForceTriple, TaxelLsbTriple } from "../protocol/codec";

const ASCII = new TextEncoder();

export async function sha256Hex(data: Uint8Array | string): Promise<string> {
  const bytes = typeof data === "string" ? ASCII.encode(data) : data;
  // Copy into a standalone ArrayBuffer so WebCrypto never complains about SharedArrayBuffer views
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", copy.buffer);
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function canonicalFloat32(value: number): number {
  if (!Number.isFinite(value)) return 0;
  const f = Math.fround(value);
  return f === 0 ? 0 : f; // normalizes -0.0 to +0.0
}

function formatPyTuple(shape: readonly number[]): string {
  if (shape.length === 1) return `(${shape[0]},)`;
  return `(${shape.join(", ")})`;
}

/**
 * Compute canonical `raw_tactile_sha256` identical to
 * `paxini_grip.episode_qc.compute_raw_tactile_sha256(taxels_arr, wrench_arr)`.
 */
export async function computeRawTactileSha256(
  taxelsLsb: readonly (readonly (readonly TaxelLsbTriple[])[])[],
  wrenchN: readonly (readonly ForceTriple[])[],
  nFingers: number,
  nTaxels: number,
): Promise<string> {
  const T = Math.min(taxelsLsb.length, wrenchN.length);
  const taxF32 = new Float32Array(T * nFingers * nTaxels * 3);
  const wrF32 = new Float32Array(T * nFingers * 3);

  for (let t = 0; t < T; t++) {
    for (let f = 0; f < nFingers; f++) {
      const w = wrenchN[t]?.[f];
      const wIdx = (t * nFingers + f) * 3;
      if (w) {
        wrF32[wIdx] = canonicalFloat32(w[0]);
        wrF32[wIdx + 1] = canonicalFloat32(w[1]);
        wrF32[wIdx + 2] = canonicalFloat32(w[2]);
      }
      const pts = taxelsLsb[t]?.[f];
      const tBase = (t * nFingers + f) * nTaxels * 3;
      if (pts) {
        const limit = Math.min(nTaxels, pts.length);
        for (let i = 0; i < limit; i++) {
          taxF32[tBase + i * 3] = canonicalFloat32(Math.trunc(pts[i][0]));
          taxF32[tBase + i * 3 + 1] = canonicalFloat32(Math.trunc(pts[i][1]));
          taxF32[tBase + i * 3 + 2] = canonicalFloat32(Math.trunc(pts[i][2]));
        }
      }
    }
  }

  const taxShape = formatPyTuple([T, nFingers, nTaxels, 3]);
  const wrShape = formatPyTuple([T, nFingers, 3]);

  const payload = concatBytes([
    ASCII.encode("paxini_raw_tactile_v1\0"),
    ASCII.encode(`taxels:${taxShape}:f32\0`),
    new Uint8Array(taxF32.buffer, taxF32.byteOffset, taxF32.byteLength),
    ASCII.encode(`wrench:${wrShape}:f32\0`),
    new Uint8Array(wrF32.buffer, wrF32.byteOffset, wrF32.byteLength),
  ]);
  return sha256Hex(payload);
}

/**
 * Compute canonical `active_contact_tactile_sha256` identical to
 * `paxini_grip.episode_qc.compute_active_contact_tactile_sha256`.
 */
export async function computeActiveContactTactileSha256(
  taxelsLsb: readonly (readonly (readonly TaxelLsbTriple[])[])[],
  wrenchN: readonly (readonly ForceTriple[])[],
  nFingers: number,
  nTaxels: number,
  options?: {
    contactFzThresholdN?: number;
    contactThresholdLsb?: number;
    minActiveFrames?: number;
  },
): Promise<string> {
  const thresholdN = options?.contactFzThresholdN ?? 0.35;
  const thresholdLsb = options?.contactThresholdLsb ?? 3;
  const minActiveFrames = options?.minActiveFrames ?? 5;

  const T = Math.min(taxelsLsb.length, wrenchN.length);
  if (T < minActiveFrames || nFingers <= 0) return "";

  const holding = new Array<boolean>(nFingers).fill(false);
  const activeIndices: number[] = [];

  for (let t = 0; t < T; t++) {
    let anyContact = false;
    for (let f = 0; f < nFingers; f++) {
      const fz = canonicalFloat32(wrenchN[t]?.[f]?.[2] ?? 0);
      const pts = taxelsLsb[t]?.[f] ?? [];
      const touching = isFingertipContact(fz, pts, {
        thresholdN,
        thresholdLsb,
        holding: holding[f],
        relaxed: false,
      });
      holding[f] = touching;
      if (touching) anyContact = true;
    }
    if (anyContact) activeIndices.push(t);
  }

  if (activeIndices.length < minActiveFrames) return "";
  const sIdx = activeIndices[0];
  const eIdx = activeIndices[activeIndices.length - 1] + 1;
  const subLen = eIdx - sIdx;
  if (subLen < minActiveFrames) return "";

  const subTaxF32 = new Float32Array(subLen * nFingers * nTaxels * 3);
  const subWrF32 = new Float32Array(subLen * nFingers * 3);

  for (let ti = 0; ti < subLen; ti++) {
    const t = sIdx + ti;
    for (let f = 0; f < nFingers; f++) {
      const w = wrenchN[t]?.[f];
      const wIdx = (ti * nFingers + f) * 3;
      if (w) {
        subWrF32[wIdx] = canonicalFloat32(w[0]);
        subWrF32[wIdx + 1] = canonicalFloat32(w[1]);
        subWrF32[wIdx + 2] = canonicalFloat32(w[2]);
      }
      const pts = taxelsLsb[t]?.[f];
      const tBase = (ti * nFingers + f) * nTaxels * 3;
      if (pts) {
        const limit = Math.min(nTaxels, pts.length);
        for (let i = 0; i < limit; i++) {
          subTaxF32[tBase + i * 3] = canonicalFloat32(Math.trunc(pts[i][0]));
          subTaxF32[tBase + i * 3 + 1] = canonicalFloat32(
            Math.trunc(pts[i][1]),
          );
          subTaxF32[tBase + i * 3 + 2] = canonicalFloat32(
            Math.trunc(pts[i][2]),
          );
        }
      }
    }
  }

  const taxShape = formatPyTuple([subLen, nFingers, nTaxels, 3]);
  const wrShape = formatPyTuple([subLen, nFingers, 3]);

  const payload = concatBytes([
    ASCII.encode("paxini_active_contact_tactile_v1\0"),
    ASCII.encode(`taxels:${taxShape}:f32\0`),
    new Uint8Array(
      subTaxF32.buffer,
      subTaxF32.byteOffset,
      subTaxF32.byteLength,
    ),
    ASCII.encode(`wrench:${wrShape}:f32\0`),
    new Uint8Array(subWrF32.buffer, subWrF32.byteOffset, subWrF32.byteLength),
  ]);
  return sha256Hex(payload);
}
