/**
 * Pure byte-exact wire protocol codec and streaming frame parser for the
 * PaXini GEN4/GEN3 High-Speed Communication Board.
 *
 * Parity target: `paxini_grip/protocol.py` and `paxini_sdk` 0.1.0
 * (`protocol.py` + `boards/high_speed.py`).
 */

import {
  AUTO_PUSH_HEAD,
  DATA_TYPE_DISTRIBUTED,
  DATA_TYPE_RESULTANT,
  FORCE_SCALE_N,
  HS_FC_CALIBRATE,
  HS_FC_READ,
  MODULE_NAMES,
  REG_CALIBRATE_TRIGGER,
  REQ_HEAD,
  RESP_HEAD,
} from "./constants";

export class PaxiniProtocolError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PaxiniProtocolError";
  }
}

export class ChecksumError extends PaxiniProtocolError {
  constructor(message: string) {
    super(message);
    this.name = "ChecksumError";
  }
}

export class FrameError extends PaxiniProtocolError {
  constructor(message: string) {
    super(message);
    this.name = "FrameError";
  }
}

export class DeviceError extends PaxiniProtocolError {
  readonly code: number;
  constructor(message: string, code = 0) {
    super(message);
    this.name = "DeviceError";
    this.code = code;
  }
}

export type ForceTriple = [number, number, number];
export type TaxelLsbTriple = [number, number, number];

export interface HighSpeedResponse {
  reserved: number;
  funcCode: number;
  regAddr: number;
  dataLen: number;
  data: Uint8Array;
  raw: Uint8Array;
}

export interface AutoPushPacket {
  reserved: number;
  validFrameLen: number;
  errorCode: number;
  payload: Uint8Array;
  raw: Uint8Array;
}

export interface AutoPushConfig {
  activeModules: number[];
  hasResultant: boolean;
  hasDistributed: boolean;
  pointCounts: Record<number, number>;
}

export interface DecodedModuleFrame {
  moduleName: string;
  moduleIndex: number;
  resultantLsb: ForceTriple;
  resultantN: ForceTriple;
  distributedLsb: TaxelLsbTriple[];
  distributedN: Float32Array; // length = nPoints * 3 [fx, fy, fz, ...]
  nPoints: number;
}

export interface DecodedAutoPushFrame {
  errorCode: number;
  modules: Record<string, DecodedModuleFrame>;
  raw: Uint8Array;
}

// ---- Checksum (Modbus-style 8-bit two's-complement LRC) --------------------

export function computeLrc(data: Uint8Array): number {
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    sum = (sum + data[i]) & 0xff;
  }
  return ((~sum) + 1) & 0xff;
}

export function verifyLrc(frame: Uint8Array): void {
  if (frame.length < 2) {
    throw new ChecksumError(`Frame too short for LRC (${frame.length} bytes)`);
  }
  const expected = computeLrc(frame.subarray(0, frame.length - 1));
  const actual = frame[frame.length - 1];
  if (expected !== actual) {
    throw new ChecksumError(
      `LRC mismatch: expected 0x${expected.toString(16).padStart(2, "0").toUpperCase()}, ` +
        `got 0x${actual.toString(16).padStart(2, "0").toUpperCase()}`,
    );
  }
}

// ---- Force Decoding Helpers ------------------------------------------------

export function signedInt8(byte: number): number {
  return byte >= 128 ? byte - 256 : byte;
}

/**
 * Decode High-Speed 6-byte module resultant force [Fx_lo, Fx_hi, Fy_lo, Fy_hi, Fz_lo, Fz_hi]
 * using the verified PaXini low-byte rule: Fx/Fy signed int8, Fz unsigned uint8.
 */
export function decodeResultant6Bytes(buf: Uint8Array, offset = 0): ForceTriple {
  if (buf.length - offset < 6) {
    throw new FrameError(
      `Expected 6 bytes for resultant force, got ${buf.length - offset}`,
    );
  }
  return [
    signedInt8(buf[offset]),
    signedInt8(buf[offset + 2]),
    buf[offset + 4],
  ];
}

export function decodeForce3Bytes(buf: Uint8Array, offset = 0): TaxelLsbTriple {
  if (buf.length - offset < 3) {
    throw new FrameError(
      `Expected 3 bytes for force triple, got ${buf.length - offset}`,
    );
  }
  return [
    signedInt8(buf[offset]),
    signedInt8(buf[offset + 1]),
    buf[offset + 2],
  ];
}

export function countsToNewtons(
  counts: ForceTriple,
  scale = FORCE_SCALE_N,
): ForceTriple {
  return [
    Math.round(counts[0] * scale * 1000) / 1000,
    Math.round(counts[1] * scale * 1000) / 1000,
    Math.round(counts[2] * scale * 1000) / 1000,
  ];
}

export function decodeDistributedArray(
  buf: Uint8Array,
  nPoints: number,
  offset = 0,
  scale = FORCE_SCALE_N,
): { lsb: TaxelLsbTriple[]; newtons: Float32Array } {
  const expected = nPoints * 3;
  if (buf.length - offset < expected) {
    throw new FrameError(
      `Distributed payload truncated: need ${expected} bytes, got ${buf.length - offset}`,
    );
  }
  const lsb: TaxelLsbTriple[] = new Array(nPoints);
  const newtons = new Float32Array(expected);
  for (let i = 0; i < nPoints; i++) {
    const base = offset + i * 3;
    const fx = signedInt8(buf[base]);
    const fy = signedInt8(buf[base + 1]);
    const fz = buf[base + 2];
    lsb[i] = [fx, fy, fz];
    newtons[i * 3] = fx * scale;
    newtons[i * 3 + 1] = fy * scale;
    newtons[i * 3 + 2] = fz * scale;
  }
  return { lsb, newtons };
}

// ---- Request Builders ------------------------------------------------------

export function buildHsRequest(
  funcCode: number,
  regAddr: number,
  options?: { data?: Uint8Array; dataLen?: number },
): Uint8Array {
  const payload = options?.data ?? new Uint8Array(0);
  let dataLen = options?.dataLen;
  if (dataLen === undefined) {
    if (funcCode === HS_FC_READ) {
      throw new Error("dataLen is required for High-Speed read requests");
    }
    dataLen = payload.length;
  }

  const out = new Uint8Array(8 + payload.length + 1);
  out[0] = REQ_HEAD[0];
  out[1] = REQ_HEAD[1];
  out[2] = 0x00;
  out[3] = funcCode & 0xff;
  out[4] = regAddr & 0xff;
  out[5] = (regAddr >> 8) & 0xff;
  out[6] = dataLen & 0xff;
  out[7] = (dataLen >> 8) & 0xff;
  out.set(payload, 8);
  out[8 + payload.length] = computeLrc(out.subarray(0, 8 + payload.length));
  return out;
}

/**
 * Exact GEN4/GEN3 High-Speed hardware zero-calibration frame:
 * `55 AA 00 17 02 00 01 00 01 E6`
 */
export function buildHsCalibrateFrame(): Uint8Array {
  return buildHsRequest(HS_FC_CALIBRATE, REG_CALIBRATE_TRIGGER, {
    data: new Uint8Array([0x01]),
  });
}

// ---- Response & Auto-Push Parsers ------------------------------------------

export function parseHsResponse(frame: Uint8Array): HighSpeedResponse {
  if (frame.length < 9) {
    throw new FrameError(`HS response too short (${frame.length} bytes)`);
  }
  if (frame[0] !== RESP_HEAD[0] || frame[1] !== RESP_HEAD[1]) {
    throw new FrameError(
      `Unexpected HS response head: ${toHex(frame.subarray(0, 2))}`,
    );
  }
  const reserved = frame[2];
  const funcCode = frame[3];
  const regAddr = frame[4] | (frame[5] << 8);
  const dataLen = frame[6] | (frame[7] << 8);
  const totalLen = 8 + dataLen + 1;
  if (frame.length < totalLen) {
    throw new FrameError(
      `HS response truncated: need ${totalLen}, got ${frame.length}`,
    );
  }
  const sliced = frame.slice(0, totalLen);
  verifyLrc(sliced);
  if (funcCode & 0x80) {
    const err = funcCode & 0x7f;
    throw new DeviceError(
      `HS board error 0x${err.toString(16).padStart(2, "0").toUpperCase()} at reg 0x${regAddr.toString(16).padStart(4, "0").toUpperCase()}`,
      err,
    );
  }
  return {
    reserved,
    funcCode,
    regAddr,
    dataLen,
    data: sliced.slice(8, 8 + dataLen),
    raw: sliced,
  };
}

export function parseAutoPush(frame: Uint8Array): AutoPushPacket {
  if (frame.length < 7) {
    throw new FrameError(`Auto-push frame too short (${frame.length} bytes)`);
  }
  if (frame[0] !== AUTO_PUSH_HEAD[0] || frame[1] !== AUTO_PUSH_HEAD[1]) {
    throw new FrameError(
      `Unexpected auto-push head: ${toHex(frame.subarray(0, 2))}`,
    );
  }
  const reserved = frame[2];
  const validFrameLen = frame[3] | (frame[4] << 8);
  const errorCode = frame[5];
  const payloadLen = Math.max(0, validFrameLen - 1);
  const totalLen = 6 + payloadLen + 1;
  if (frame.length < totalLen) {
    throw new FrameError(
      `Auto-push truncated: need ${totalLen}, got ${frame.length}`,
    );
  }
  const sliced = frame.slice(0, totalLen);
  verifyLrc(sliced);
  return {
    reserved,
    validFrameLen,
    errorCode,
    payload: sliced.slice(6, 6 + payloadLen),
    raw: sliced,
  };
}

export function parseActiveModules(bitmap4Bytes: Uint8Array): number[] {
  if (bitmap4Bytes.length < 4) {
    throw new FrameError(
      `Active module bitmap must be 4 bytes, got ${bitmap4Bytes.length}`,
    );
  }
  const active: number[] = [];
  for (let byteIdx = 0; byteIdx < 4; byteIdx++) {
    const b = bitmap4Bytes[byteIdx];
    for (let bit = 0; bit < 8; bit++) {
      const idx = byteIdx * 8 + bit;
      if (idx < MODULE_NAMES.length && (b & (1 << bit)) !== 0) {
        active.push(idx);
      }
    }
  }
  return active;
}

export function buildAutoPushConfig(
  bitmap4Bytes: Uint8Array,
  dataTypeByte: number,
  pointCounts56Bytes: Uint8Array,
): AutoPushConfig {
  const activeModules = parseActiveModules(bitmap4Bytes);
  const pointCounts: Record<number, number> = {};
  for (const m of activeModules) {
    const off = m * 2;
    pointCounts[m] =
      off + 1 < pointCounts56Bytes.length
        ? pointCounts56Bytes[off] | (pointCounts56Bytes[off + 1] << 8)
        : 0;
  }
  return {
    activeModules,
    hasResultant: (dataTypeByte & DATA_TYPE_RESULTANT) !== 0,
    hasDistributed: (dataTypeByte & DATA_TYPE_DISTRIBUTED) !== 0,
    pointCounts,
  };
}

export function expectedAutoPushPayloadBytes(config: AutoPushConfig): number {
  let total = 0;
  for (const m of config.activeModules) {
    if (config.hasResultant) total += 6;
    if (config.hasDistributed) total += (config.pointCounts[m] ?? 0) * 3;
  }
  return total;
}

export function decodeAutoPushPayload(
  payload: Uint8Array,
  config: AutoPushConfig,
): Record<string, DecodedModuleFrame> {
  const expected = expectedAutoPushPayloadBytes(config);
  if (payload.length < expected) {
    throw new FrameError(
      `Auto-push payload too short: need ${expected} bytes, got ${payload.length}`,
    );
  }
  const out: Record<string, DecodedModuleFrame> = {};
  let offset = 0;
  for (const m of config.activeModules) {
    const moduleName = MODULE_NAMES[m] ?? `Module-${m}`;
    let resultantLsb: ForceTriple = [0, 0, 0];
    let resultantN: ForceTriple = [0, 0, 0];
    if (config.hasResultant) {
      resultantLsb = decodeResultant6Bytes(payload, offset);
      resultantN = countsToNewtons(resultantLsb);
      offset += 6;
    }
    let distributedLsb: TaxelLsbTriple[] = [];
    let distributedN: Float32Array = new Float32Array(0);
    let nPoints = 0;
    if (config.hasDistributed) {
      nPoints = config.pointCounts[m] ?? 0;
      const decoded = decodeDistributedArray(payload, nPoints, offset);
      distributedLsb = decoded.lsb;
      distributedN = decoded.newtons;
      offset += nPoints * 3;
    }
    out[moduleName] = {
      moduleName,
      moduleIndex: m,
      resultantLsb,
      resultantN,
      distributedLsb,
      distributedN,
      nPoints,
    };
  }
  return out;
}

export function decodeAutoPushFrame(
  rawFrame: Uint8Array,
  config: AutoPushConfig,
): DecodedAutoPushFrame {
  const pkt = parseAutoPush(rawFrame);
  return {
    errorCode: pkt.errorCode,
    modules: decodeAutoPushPayload(pkt.payload, config),
    raw: pkt.raw,
  };
}

// ---- Streaming Frame Reassembler (for chunked Web Serial ReadableStream) ---

export type ParsedStreamItem =
  | { kind: "hs_response"; frame: HighSpeedResponse }
  | { kind: "auto_push"; packet: AutoPushPacket };

const MAX_STREAM_BUFFER_BYTES = 65536;
const MAX_PLAUSIBLE_PAYLOAD_BYTES = 16384;

/**
 * Incremental byte-stream framer that extracts length-delimited `AA 55`
 * (normal response) and `AA 56` (auto-push) frames from arbitrary USB-CDC
 * chunks. Resynchronizes cleanly past stray bytes or corrupted LRC frames.
 */
export class HighSpeedFrameFramer {
  private buf: Uint8Array = new Uint8Array(0);
  droppedCorruptFrames = 0;

  clear(): void {
    this.buf = new Uint8Array(0);
  }

  get bufferedBytes(): number {
    return this.buf.length;
  }

  push(chunk: Uint8Array): ParsedStreamItem[] {
    if (chunk.length > 0) {
      const merged = new Uint8Array(this.buf.length + chunk.length);
      merged.set(this.buf, 0);
      merged.set(chunk, this.buf.length);
      this.buf =
        merged.length > MAX_STREAM_BUFFER_BYTES
          ? merged.slice(merged.length - MAX_STREAM_BUFFER_BYTES)
          : merged;
    }

    const items: ParsedStreamItem[] = [];
    let cursor = 0;

    while (cursor + 2 <= this.buf.length) {
      // Seek AA 55 or AA 56
      if (
        this.buf[cursor] !== 0xaa ||
        (this.buf[cursor + 1] !== 0x55 && this.buf[cursor + 1] !== 0x56)
      ) {
        cursor++;
        continue;
      }

      const isAutoPush = this.buf[cursor + 1] === 0x56;
      if (isAutoPush) {
        if (this.buf.length - cursor < 7) break;
        const validFrameLen =
          this.buf[cursor + 3] | (this.buf[cursor + 4] << 8);
        const payloadLen = Math.max(0, validFrameLen - 1);
        if (validFrameLen === 0 || payloadLen > MAX_PLAUSIBLE_PAYLOAD_BYTES) {
          this.droppedCorruptFrames++;
          cursor += 2;
          continue;
        }
        const totalLen = 6 + payloadLen + 1;
        if (this.buf.length - cursor < totalLen) break;
        const candidate = this.buf.subarray(cursor, cursor + totalLen);
        try {
          const packet = parseAutoPush(candidate);
          items.push({ kind: "auto_push", packet });
          cursor += totalLen;
        } catch {
          this.droppedCorruptFrames++;
          cursor += 2;
        }
      } else {
        if (this.buf.length - cursor < 9) break;
        const dataLen = this.buf[cursor + 6] | (this.buf[cursor + 7] << 8);
        if (dataLen > MAX_PLAUSIBLE_PAYLOAD_BYTES) {
          this.droppedCorruptFrames++;
          cursor += 2;
          continue;
        }
        const totalLen = 8 + dataLen + 1;
        if (this.buf.length - cursor < totalLen) break;
        const candidate = this.buf.subarray(cursor, cursor + totalLen);
        try {
          const frame = parseHsResponse(candidate);
          items.push({ kind: "hs_response", frame });
          cursor += totalLen;
        } catch (err) {
          if (err instanceof DeviceError) {
            // Valid LRC but device error flag set — advance past entire frame
            this.droppedCorruptFrames++;
            cursor += totalLen;
          } else {
            this.droppedCorruptFrames++;
            cursor += 2;
          }
        }
      }
    }

    if (cursor > 0) {
      this.buf = this.buf.slice(cursor);
    }
    return items;
  }
}

export function toHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function fromHex(hex: string): Uint8Array {
  const clean = hex.replace(/\s+/g, "");
  if (clean.length % 2 !== 0) {
    throw new Error(`Invalid hex string length: ${clean.length}`);
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
