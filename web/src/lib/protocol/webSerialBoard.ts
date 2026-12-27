/**
 * Web Serial API driver for PaXini GEN4/GEN3 High-Speed Communication Board.
 *
 * Implements the exact register sequence & resilient auto-push streaming used by
 * desktop Worker Mode (`paxini_grip/sensor.py::read_high_speed_board_info` and
 * `stream_auto_push_resilient`), over Chromium's Web Serial API (921600 8N1).
 */

import {
  AutoPushConfig,
  AutoPushPacket,
  DecodedAutoPushFrame,
  DeviceError,
  ForceTriple,
  HighSpeedFrameFramer,
  HighSpeedResponse,
  TaxelLsbTriple,
  buildAutoPushConfig,
  buildHsCalibrateFrame,
  buildHsRequest,
  decodeAutoPushPayload,
} from "./codec";
import {
  DEFAULT_BAUDRATE,
  DEFAULT_GEN3_RATE_HZ,
  DEFAULT_GEN4_RATE_HZ,
  HS_FC_CALIBRATE,
  HS_FC_READ,
  HS_FC_WRITE,
  MODULE_NAMES,
  PAXINI_WEB_SERIAL_FILTERS,
  REG_ACTIVE_BITMAP,
  REG_AUTO_PUSH,
  REG_DATA_TYPE,
  REG_POINT_COUNTS,
  REG_POINT_COUNTS_LEN,
  REG_VERSION,
  REG_VERSION_LEN,
} from "./constants";

// Minimal Web Serial type declarations so strict TS compiles everywhere without extra @types deps.
export interface SerialPortLike {
  readonly readable: ReadableStream<Uint8Array> | null;
  readonly writable: WritableStream<Uint8Array> | null;
  open(options: {
    baudRate: number;
    dataBits?: 7 | 8;
    stopBits?: 1 | 2;
    parity?: "none" | "even" | "odd";
    bufferSize?: number;
    flowControl?: "none" | "hardware";
  }): Promise<void>;
  close(): Promise<void>;
  getInfo?(): { usbVendorId?: number; usbProductId?: number };
}

export interface NavigatorSerialLike {
  requestPort(options?: {
    filters?: readonly { usbVendorId: number; usbProductId?: number }[];
  }): Promise<SerialPortLike>;
  getPorts(): Promise<SerialPortLike[]>;
}

export interface HardwareFrameSample {
  timestampS: number;
  forcesN: Record<string, ForceTriple>;
  distributedLsb: Record<string, TaxelLsbTriple[]>;
  errorCode: number;
  faultedFingers: string[];
  isMock: boolean;
  sourceProvenance: "original_physical" | "synthetic_fixture";
}

export interface BoardInfo {
  firmware: string;
  config: AutoPushConfig;
  fingerNames: string[];
  pointCountsByFinger: Record<string, number>;
  generation: 3 | 4;
  nominalRateHz: number;
  usbVendorId?: number;
  usbProductId?: number;
}

export interface WebSerialBoardCallbacks {
  onFrame: (sample: HardwareFrameSample, decoded: DecodedAutoPushFrame) => void;
  onWarning?: (message: string, code?: number) => void;
  onError?: (error: Error) => void;
  onDisconnect?: () => void;
}

export function getNavigatorSerial(): NavigatorSerialLike | null {
  if (typeof navigator === "undefined") return null;
  const nav = navigator as unknown as { serial?: NavigatorSerialLike };
  return nav.serial ?? null;
}

export function isWebSerialSupported(): boolean {
  return getNavigatorSerial() !== null;
}

export async function requestPaxiniPort(options?: {
  allowAllSerialPorts?: boolean;
}): Promise<SerialPortLike> {
  const serial = getNavigatorSerial();
  if (!serial) {
    throw new Error(
      "Web Serial API is not supported in this browser. Use desktop Chrome or Edge over HTTPS (or localhost).",
    );
  }
  if (options?.allowAllSerialPorts) {
    return serial.requestPort();
  }
  return serial.requestPort({ filters: PAXINI_WEB_SERIAL_FILTERS });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Web Serial driver for one PaXini GEN4/GEN3 High-Speed Communication Board.
 *
 * Works with both real `navigator.serial` ports and in-memory mock `SerialPortLike`
 * streams for deterministic testing.
 */
export class HighSpeedWebSerialBoard {
  private readonly port: SerialPortLike;
  private readonly baudRate: number;
  private readonly responseTimeoutMs: number;
  private readonly framer = new HighSpeedFrameFramer();
  private reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  private inFlightRead: Promise<ReadableStreamReadResult<Uint8Array>> | null =
    null;
  private rxQueue: Uint8Array[] = [];
  private streamClosed = false;
  private isOpen = false;
  private streaming = false;
  private stopRequested = false;
  private readLoopPromise: Promise<void> | null = null;
  private pendingHsResolvers: Array<{
    resolve: (resp: HighSpeedResponse) => void;
    reject: (err: Error) => void;
  }> = [];
  private pendingAutoPushResolvers: Array<{
    resolve: (pkt: AutoPushPacket) => void;
    reject: (err: Error) => void;
  }> = [];
  private boardInfo: BoardInfo | null = null;

  constructor(
    port: SerialPortLike,
    options?: { baudRate?: number; responseTimeoutMs?: number },
  ) {
    this.port = port;
    this.baudRate = options?.baudRate ?? DEFAULT_BAUDRATE;
    this.responseTimeoutMs = options?.responseTimeoutMs ?? 1200;
  }

  get info(): BoardInfo | null {
    return this.boardInfo;
  }

  get isStreaming(): boolean {
    return this.streaming;
  }

  async open(): Promise<void> {
    if (this.isOpen) return;
    await this.port.open({
      baudRate: this.baudRate,
      dataBits: 8,
      stopBits: 1,
      parity: "none",
      flowControl: "none",
      bufferSize: 65536,
    });
    this.isOpen = true;
    this.framer.clear();
  }

  private async writeBytes(data: Uint8Array): Promise<void> {
    if (!this.port.writable) {
      throw new Error("Serial port is not writable");
    }
    const writer = this.port.writable.getWriter();
    try {
      await writer.write(data);
    } finally {
      writer.releaseLock();
    }
  }

  private ensureReader(): ReadableStreamDefaultReader<Uint8Array> {
    if (!this.reader) {
      if (!this.port.readable) {
        throw new Error("Serial port is not readable");
      }
      this.reader = this.port.readable.getReader();
    }
    return this.reader;
  }

  private async releaseReader(): Promise<void> {
    this.inFlightRead = null;
    this.rxQueue = [];
    this.streamClosed = false;
    if (this.reader) {
      try {
        await this.reader.cancel();
      } catch {
        // Ignore cancel errors on already-closed ports
      }
      try {
        this.reader.releaseLock();
      } catch {
        // Ignore lock release errors
      }
      this.reader = null;
    }
  }

  /**
   * Ensure a single `reader.read()` is in flight and buffer its resolved chunk
   * into `rxQueue` so bytes arriving between `drainBriefly()` and `readUntil()`
   * are NEVER dropped.
   */
  private ensureInFlightRead(): Promise<void> {
    if (!this.inFlightRead) {
      const reader = this.ensureReader();
      this.inFlightRead = reader.read().then((res) => {
        this.inFlightRead = null;
        if (res.done) {
          this.streamClosed = true;
        } else if (res.value && res.value.length > 0) {
          this.rxQueue.push(res.value);
        }
        return res;
      });
    }
    return this.inFlightRead.then(() => undefined);
  }

  private async readChunkWithTimeout(
    timeoutMs: number,
  ): Promise<{ value?: Uint8Array; done: boolean } | { timeout: true }> {
    if (this.rxQueue.length > 0) {
      return { value: this.rxQueue.shift(), done: false };
    }
    if (this.streamClosed) {
      return { done: true };
    }
    const raced = await Promise.race([
      this.ensureInFlightRead().then(() => "ready" as const),
      sleep(timeoutMs).then(() => "timeout" as const),
    ]);
    if (raced === "timeout") {
      return { timeout: true };
    }
    if (this.rxQueue.length > 0) {
      return { value: this.rxQueue.shift(), done: false };
    }
    return { done: this.streamClosed };
  }

  /**
   * Read from the serial stream until a matching item arrives or timeout elapses.
   * Only used during non-streaming command/response handshake.
   */
  private async readUntil<T>(
    kind: "hs_response" | "auto_push",
    timeoutMs = this.responseTimeoutMs,
  ): Promise<T> {
    const deadline = Date.now() + timeoutMs;

    while (Date.now() < deadline) {
      const remaining = Math.max(10, deadline - Date.now());
      const readResult = await this.readChunkWithTimeout(remaining);

      if ("timeout" in readResult) {
        break;
      }
      if (readResult.done) {
        throw new Error("Serial stream closed while waiting for response");
      }
      if (!readResult.value || readResult.value.length === 0) continue;

      const items = this.framer.push(readResult.value);
      for (const item of items) {
        if (kind === "hs_response" && item.kind === "hs_response") {
          return item.frame as T;
        }
        if (kind === "auto_push" && item.kind === "auto_push") {
          return item.packet as T;
        }
      }
    }
    throw new Error(
      `Timed out waiting for ${kind} after ${timeoutMs}ms (buffered ${this.framer.bufferedBytes} bytes)`,
    );
  }

  /**
   * Quiesce lingering auto-push traffic (mirrors `quiesce_high_speed_board`).
   */
  async quiesce(attempts = 3): Promise<void> {
    const disableReq = buildHsRequest(HS_FC_WRITE, REG_AUTO_PUSH, {
      data: new Uint8Array([0x00]),
    });
    for (let i = 0; i < attempts; i++) {
      try {
        await this.writeBytes(disableReq);
      } catch {
        // Best-effort disable
      }
      await sleep(45);
      await this.drainBriefly(35);
      this.framer.clear();
    }
  }

  private async drainBriefly(ms: number): Promise<void> {
    if (!this.port.readable) return;
    const deadline = Date.now() + ms;
    while (Date.now() < deadline) {
      const remaining = Math.max(5, deadline - Date.now());
      const res = await this.readChunkWithTimeout(remaining);
      if ("timeout" in res || res.done) break;
    }
  }

  async readRegister(regAddr: number, length: number): Promise<Uint8Array> {
    if (this.streaming) {
      throw new Error("Cannot read register while auto-push stream is active");
    }
    this.framer.clear();
    const req = buildHsRequest(HS_FC_READ, regAddr, { dataLen: length });
    await this.writeBytes(req);
    const resp = await this.readUntil<HighSpeedResponse>("hs_response");
    if (resp.funcCode !== HS_FC_READ) {
      throw new Error(
        `Unexpected response func code 0x${resp.funcCode.toString(16)} (expected 0x03)`,
      );
    }
    if (resp.data.length < length) {
      throw new Error(
        `Short register read at 0x${regAddr.toString(16)}: wanted ${length}, got ${resp.data.length}`,
      );
    }
    return resp.data.slice(0, length);
  }

  async readVersion(): Promise<string> {
    const raw = await this.readRegister(REG_VERSION, REG_VERSION_LEN);
    return new TextDecoder("ascii")
      .decode(raw)
      .replace(/[\0 ]+$/g, "")
      .trim();
  }

  async readAutoPushConfig(): Promise<AutoPushConfig> {
    const bitmap = await this.readRegister(REG_ACTIVE_BITMAP, 4);
    const dtype = (await this.readRegister(REG_DATA_TYPE, 1))[0];
    const counts = await this.readRegister(REG_POINT_COUNTS, REG_POINT_COUNTS_LEN);
    return buildAutoPushConfig(bitmap, dtype, counts);
  }

  /**
   * Initialize board: quiesce, read firmware version and active fingertip layout.
   * Mirrors `paxini_grip.sensor.read_high_speed_board_info`.
   */
  async initialize(options?: { retries?: number }): Promise<BoardInfo> {
    const retries = options?.retries ?? 3;
    let lastErr: Error | null = null;
    for (let attempt = 0; attempt < retries; attempt++) {
      try {
        if (attempt > 0) {
          await this.quiesce(2);
        } else {
          // Send one quiet disable first in case previous tab left stream running
          await this.quiesce(1);
        }
        const firmware = await this.readVersion();
        const config = await this.readAutoPushConfig();
        const fingerNames = config.activeModules.map(
          (idx) => MODULE_NAMES[idx] ?? `Module-${idx}`,
        );
        const pointCountsByFinger: Record<string, number> = {};
        const taxelCounts: number[] = [];
        for (const idx of config.activeModules) {
          const name = MODULE_NAMES[idx] ?? `Module-${idx}`;
          const cnt = config.pointCounts[idx] ?? 0;
          pointCountsByFinger[name] = cnt;
          if (cnt > 0) taxelCounts.push(cnt);
        }
        const dominantTaxels =
          taxelCounts.length > 0
            ? taxelCounts.sort((a, b) => a - b)[Math.floor(taxelCounts.length / 2)]
            : 85;
        const generation: 3 | 4 = dominantTaxels >= 70 ? 4 : 3;
        const usbInfo = this.port.getInfo?.();
        this.boardInfo = {
          firmware,
          config,
          fingerNames,
          pointCountsByFinger,
          generation,
          nominalRateHz:
            generation === 4 ? DEFAULT_GEN4_RATE_HZ : DEFAULT_GEN3_RATE_HZ,
          usbVendorId: usbInfo?.usbVendorId,
          usbProductId: usbInfo?.usbProductId,
        };
        return this.boardInfo;
      } catch (err) {
        lastErr = err instanceof Error ? err : new Error(String(err));
      }
    }
    throw lastErr ?? new Error("Failed to initialize PaXini board");
  }

  /**
   * Hardware zero calibration (`55 AA 00 17 02 00 01 00 01 E6`).
   * Caller MUST verify the hand is open and unloaded before invoking.
   */
  async hardwareCalibrate(): Promise<void> {
    const wasStreaming = this.streaming;
    if (wasStreaming) {
      await this.stopStreaming();
    }
    this.framer.clear();
    await this.writeBytes(buildHsCalibrateFrame());
    try {
      const resp = await this.readUntil<HighSpeedResponse>("hs_response", 600);
      if (resp.funcCode === HS_FC_CALIBRATE && resp.data.length > 0 && resp.data[0] !== 0) {
        throw new DeviceError(
          `Hardware calibration failed with status 0x${resp.data[0].toString(16)}`,
          resp.data[0],
        );
      }
    } catch (err) {
      if (err instanceof DeviceError) throw err;
      // Some firmwares settle silently after 0x17; drain window like read_high_speed_board_info
    }
    await sleep(180);
    await this.drainBriefly(40);
    this.framer.clear();
  }

  /**
   * Start resilient 91 Hz auto-push streaming (`AA 56` frames).
   * Mirrors `stream_auto_push_resilient`: warns on non-zero `errorCode` (e.g. 0x17)
   * instead of aborting, so healthy fingertips continue streaming.
   */
  async startStreaming(callbacks: WebSerialBoardCallbacks): Promise<void> {
    if (this.streaming) return;
    const info = this.boardInfo ?? (await this.initialize());
    if (info.fingerNames.length === 0) {
      throw new Error(
        "High-Speed board reports zero active fingertips. Check FPC cables.",
      );
    }

    this.streaming = true;
    this.stopRequested = false;
    this.framer.clear();

    const enableReq = buildHsRequest(HS_FC_WRITE, REG_AUTO_PUSH, {
      data: new Uint8Array([0x01]),
    });
    await this.writeBytes(enableReq);

    const t0Ms = performance.now();
    let warnedErrorCode: number | null = null;
    this.ensureReader();

    this.readLoopPromise = (async () => {
      try {
        while (!this.stopRequested) {
          let value: Uint8Array | undefined;
          let done = false;
          if (this.rxQueue.length > 0) {
            value = this.rxQueue.shift();
          } else if (this.streamClosed) {
            done = true;
          } else {
            await this.ensureInFlightRead();
            if (this.rxQueue.length > 0) {
              value = this.rxQueue.shift();
            } else {
              done = this.streamClosed;
            }
          }
          if (done) {
            if (!this.stopRequested) {
              callbacks.onDisconnect?.();
            }
            break;
          }
          if (!value || value.length === 0) continue;

          const items = this.framer.push(value);
          for (const item of items) {
            if (item.kind !== "auto_push") continue;
            const pkt = item.packet;
            if (pkt.errorCode !== 0 && warnedErrorCode !== pkt.errorCode) {
              warnedErrorCode = pkt.errorCode;
              callbacks.onWarning?.(
                `GEN4 board reported sensor warning 0x${pkt.errorCode.toString(16).padStart(2, "0").toUpperCase()} — continuing to stream healthy fingertips.`,
                pkt.errorCode,
              );
            }
            try {
              const modules = decodeAutoPushPayload(pkt.payload, info.config);
              const forcesN: Record<string, ForceTriple> = {};
              const distributedLsb: Record<string, TaxelLsbTriple[]> = {};
              const faultedFingers: string[] = [];

              for (const [name, mod] of Object.entries(modules)) {
                forcesN[name] = mod.resultantN;
                distributedLsb[name] = mod.distributedLsb;
                if (
                  Math.abs(mod.resultantN[2]) >= 25.4 ||
                  Math.abs(mod.resultantN[0]) >= 25.4 ||
                  Math.abs(mod.resultantN[1]) >= 25.4
                ) {
                  faultedFingers.push(name);
                }
              }

              const sample: HardwareFrameSample = {
                timestampS: Math.round((performance.now() - t0Ms)) / 1000,
                forcesN,
                distributedLsb,
                errorCode: pkt.errorCode,
                faultedFingers,
                isMock: false,
                sourceProvenance: "original_physical",
              };
              callbacks.onFrame(sample, {
                errorCode: pkt.errorCode,
                modules,
                raw: pkt.raw,
              });
            } catch {
              // Skip individual malformed payload frames without killing stream
            }
          }
        }
      } catch (err) {
        if (!this.stopRequested) {
          callbacks.onError?.(
            err instanceof Error ? err : new Error(String(err)),
          );
          callbacks.onDisconnect?.();
        }
      } finally {
        this.streaming = false;
      }
    })();
  }

  async stopStreaming(): Promise<void> {
    this.stopRequested = true;
    const disableReq = buildHsRequest(HS_FC_WRITE, REG_AUTO_PUSH, {
      data: new Uint8Array([0x00]),
    });
    try {
      await this.writeBytes(disableReq);
    } catch {
      // Ignore write errors on disconnect
    }
    await this.releaseReader();
    if (this.readLoopPromise) {
      await this.readLoopPromise.catch(() => undefined);
      this.readLoopPromise = null;
    }
    this.streaming = false;
    this.pendingHsResolvers = [];
    this.pendingAutoPushResolvers = [];
  }

  async close(): Promise<void> {
    await this.stopStreaming();
    if (this.isOpen) {
      try {
        await this.port.close();
      } catch {
        // Ignore already-closed errors
      }
      this.isOpen = false;
    }
  }
}
