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
  ParsedStreamItem,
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
  private readerGen = 0;
  private inFlightRead: Promise<ReadableStreamReadResult<Uint8Array>> | null =
    null;
  private rxQueue: Uint8Array[] = [];
  private parsedQueue: ParsedStreamItem[] = [];
  private streamClosed = false;
  private isOpen = false;
  private streaming = false;
  private stopRequested = false;
  private readLoopPromise: Promise<void> | null = null;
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
    this.streamClosed = false;
    this.clearRxBuffers();
  }

  private clearRxBuffers(): void {
    this.framer.clear();
    this.rxQueue = [];
    this.parsedQueue = [];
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
      this.readerGen++;
      this.streamClosed = false;
      this.reader = this.port.readable.getReader();
    }
    return this.reader;
  }

  private async releaseReader(): Promise<void> {
    // Bump generation BEFORE cancelling so any cancelled in-flight read resolving
    // with `{ done: true }` is ignored and cannot poison `streamClosed`.
    this.readerGen++;
    const reader = this.reader;
    this.reader = null;
    this.inFlightRead = null;

    if (reader) {
      try {
        await reader.cancel();
      } catch {
        // Ignore cancel errors on already-closed ports
      }
      try {
        reader.releaseLock();
      } catch {
        // Ignore lock release errors
      }
    }

    // Reset stream state AFTER cancel settles so subsequent readUntil()/startStreaming()
    // starts completely clean.
    this.inFlightRead = null;
    this.streamClosed = false;
    this.clearRxBuffers();
  }

  /**
   * Ensure a single `reader.read()` is in flight and buffer its resolved chunk
   * into `rxQueue` so bytes arriving between `drainBriefly()` and `readUntil()`
   * are NEVER dropped. Guarded by `readerGen` so cancelled readers cannot mutate state.
   */
  private ensureInFlightRead(): Promise<void> {
    if (!this.inFlightRead) {
      const reader = this.ensureReader();
      const gen = this.readerGen;
      const promise = reader.read().then(
        (res) => {
          if (gen !== this.readerGen) {
            return res;
          }
          this.inFlightRead = null;
          if (res.done) {
            this.streamClosed = true;
          } else if (res.value && res.value.length > 0) {
            this.rxQueue.push(res.value);
          }
          return res;
        },
        (err) => {
          if (gen !== this.readerGen) {
            return { value: undefined, done: true } as ReadableStreamReadResult<Uint8Array>;
          }
          this.inFlightRead = null;
          throw err;
        },
      );
      this.inFlightRead = promise;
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
   * Drain bytes for `ms` and report how many bytes were observed.
   */
  private async drainBriefly(ms: number): Promise<number> {
    if (!this.port.readable) return 0;
    let drained = 0;
    while (this.rxQueue.length > 0) {
      drained += this.rxQueue.shift()!.byteLength;
    }
    const deadline = Date.now() + ms;
    while (Date.now() < deadline) {
      const remaining = Math.max(5, deadline - Date.now());
      const res = await this.readChunkWithTimeout(remaining);
      if ("timeout" in res || res.done) break;
      if (res.value) drained += res.value.byteLength;
    }
    return drained;
  }

  /**
   * Read from the serial stream until a frame matching `kind` (and optional `predicate`)
   * arrives or timeout elapses. Preserves any trailing frames parsed from the same chunk
   * in `parsedQueue` so multi-frame USB chunks never drop follow-up responses.
   */
  private async readUntil(
    kind: "hs_response",
    timeoutMs?: number,
    predicate?: (frame: HighSpeedResponse) => boolean,
  ): Promise<HighSpeedResponse>;
  private async readUntil(
    kind: "auto_push",
    timeoutMs?: number,
    predicate?: (packet: AutoPushPacket) => boolean,
  ): Promise<AutoPushPacket>;
  private async readUntil(
    kind: "hs_response" | "auto_push",
    timeoutMs = this.responseTimeoutMs,
    predicate?:
      | ((frame: HighSpeedResponse) => boolean)
      | ((packet: AutoPushPacket) => boolean),
  ): Promise<HighSpeedResponse | AutoPushPacket> {
    const deadline = Date.now() + timeoutMs;

    const tryPopMatching = (): HighSpeedResponse | AutoPushPacket | null => {
      while (this.parsedQueue.length > 0) {
        const item = this.parsedQueue.shift()!;
        if (kind === "hs_response" && item.kind === "hs_response") {
          const pred = predicate as
            | ((frame: HighSpeedResponse) => boolean)
            | undefined;
          if (!pred || pred(item.frame)) {
            return item.frame;
          }
        } else if (kind === "auto_push" && item.kind === "auto_push") {
          const pred = predicate as
            | ((packet: AutoPushPacket) => boolean)
            | undefined;
          if (!pred || pred(item.packet)) {
            return item.packet;
          }
        }
      }
      return null;
    };

    const alreadyBuffered = tryPopMatching();
    if (alreadyBuffered) return alreadyBuffered;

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
      if (items.length > 0) {
        this.parsedQueue.push(...items);
        const match = tryPopMatching();
        if (match) return match;
      }
    }
    throw new Error(
      `Timed out waiting for ${kind} after ${timeoutMs}ms (buffered ${this.framer.bufferedBytes} bytes)`,
    );
  }

  /**
   * Quiesce lingering auto-push traffic (mirrors `paxini_grip/sensor.py::quiesce_high_speed_board`).
   *
   * Checks whether the serial bus is already silent before sending `0x10` disable,
   * avoiding stray `0x10` write-ACK frames on a freshly plugged board.
   */
  async quiesce(
    attempts = 3,
    options?: { forceDisable?: boolean; quietMs?: number },
  ): Promise<boolean> {
    const forceDisable = options?.forceDisable ?? false;
    const quietMs = options?.quietMs ?? 35;

    if (!forceDisable) {
      this.clearRxBuffers();
      const observed = await this.drainBriefly(quietMs);
      this.clearRxBuffers();
      if (observed === 0) {
        return true;
      }
    }

    const disableReq = buildHsRequest(HS_FC_WRITE, REG_AUTO_PUSH, {
      data: new Uint8Array([0x00]),
    });
    for (let i = 0; i < Math.max(1, attempts); i++) {
      try {
        await this.writeBytes(disableReq);
      } catch {
        // Best-effort disable
      }
      await sleep(45);
      await this.drainBriefly(quietMs);
      this.clearRxBuffers();
      const stillBusy = await this.drainBriefly(quietMs);
      this.clearRxBuffers();
      if (stillBusy === 0) {
        return true;
      }
    }
    return false;
  }

  async readRegister(regAddr: number, length: number): Promise<Uint8Array> {
    if (this.streaming) {
      throw new Error("Cannot read register while auto-push stream is active");
    }
    this.clearRxBuffers();
    const req = buildHsRequest(HS_FC_READ, regAddr, { dataLen: length });
    await this.writeBytes(req);
    const resp = await this.readUntil(
      "hs_response",
      this.responseTimeoutMs,
      (frame) => frame.funcCode === HS_FC_READ && frame.regAddr === regAddr,
    );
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
   * Initialize board: quiesce if active, read firmware version and active fingertip layout.
   * Mirrors `paxini_grip.sensor.read_high_speed_board_info`.
   */
  async initialize(options?: { retries?: number }): Promise<BoardInfo> {
    const retries = options?.retries ?? 3;
    let lastErr: Error | null = null;
    for (let attempt = 0; attempt < retries; attempt++) {
      try {
        if (attempt === 0) {
          await this.quiesce(3, { forceDisable: false });
        } else {
          await this.quiesce(2, { forceDisable: true });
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
    this.clearRxBuffers();
    await this.writeBytes(buildHsCalibrateFrame());
    try {
      const resp = await this.readUntil(
        "hs_response",
        600,
        (frame) => frame.funcCode === HS_FC_CALIBRATE,
      );
      if (resp.data.length > 0 && resp.data[0] !== 0) {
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
    this.clearRxBuffers();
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
    this.streamClosed = false;
    this.clearRxBuffers();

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
