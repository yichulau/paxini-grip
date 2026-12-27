import { describe, expect, it } from "vitest";
import {
  AUTO_PUSH_HEAD,
  DATA_TYPE_DISTRIBUTED,
  DATA_TYPE_RESULTANT,
  GEN4_TAXELS_PER_FINGER,
  HS_FC_CALIBRATE,
  HS_FC_READ,
  HS_FC_WRITE,
  HighSpeedFrameFramer,
  HighSpeedWebSerialBoard,
  MODULE_NAMES,
  REG_ACTIVE_BITMAP,
  REG_AUTO_PUSH,
  REG_DATA_TYPE,
  REG_POINT_COUNTS,
  REG_VERSION,
  RESP_HEAD,
  buildAutoPushConfig,
  buildHsCalibrateFrame,
  buildHsRequest,
  computeLrc,
  decodeAutoPushFrame,
  decodeResultant6Bytes,
  fromHex,
  parseActiveModules,
  parseAutoPush,
  parseHsResponse,
  toHex,
  verifyLrc,
  type SerialPortLike,
} from "@/lib/protocol";

function makeHsResponse(
  funcCode: number,
  regAddr: number,
  data: Uint8Array,
): Uint8Array {
  const out = new Uint8Array(8 + data.length + 1);
  out[0] = RESP_HEAD[0];
  out[1] = RESP_HEAD[1];
  out[2] = 0x00;
  out[3] = funcCode & 0xff;
  out[4] = regAddr & 0xff;
  out[5] = (regAddr >> 8) & 0xff;
  out[6] = data.length & 0xff;
  out[7] = (data.length >> 8) & 0xff;
  out.set(data, 8);
  out[8 + data.length] = computeLrc(out.subarray(0, 8 + data.length));
  return out;
}

function makeAutoPushFrame(payload: Uint8Array, errorCode = 0): Uint8Array {
  const validFrameLen = payload.length + 1;
  const out = new Uint8Array(6 + payload.length + 1);
  out[0] = AUTO_PUSH_HEAD[0];
  out[1] = AUTO_PUSH_HEAD[1];
  out[2] = 0x00;
  out[3] = validFrameLen & 0xff;
  out[4] = (validFrameLen >> 8) & 0xff;
  out[5] = errorCode & 0xff;
  out.set(payload, 6);
  out[6 + payload.length] = computeLrc(out.subarray(0, 6 + payload.length));
  return out;
}

function buildGen4Payload(
  fingers: Array<{
    fx: number;
    fy: number;
    fz: number;
    taxels: Array<[number, number, number]>;
  }>,
): Uint8Array {
  let total = 0;
  for (const f of fingers) {
    total += 6 + f.taxels.length * 3;
  }
  const buf = new Uint8Array(total);
  let off = 0;
  for (const f of fingers) {
    // 6-byte resultant: [Fx_lo, Fx_hi, Fy_lo, Fy_hi, Fz_lo, Fz_hi]
    buf[off] = f.fx & 0xff;
    buf[off + 1] = 0x00;
    buf[off + 2] = f.fy & 0xff;
    buf[off + 3] = 0x00;
    buf[off + 4] = f.fz & 0xff;
    buf[off + 5] = 0x00;
    off += 6;
    for (const [tx, ty, tz] of f.taxels) {
      buf[off] = tx & 0xff;
      buf[off + 1] = ty & 0xff;
      buf[off + 2] = tz & 0xff;
      off += 3;
    }
  }
  return buf;
}

describe("GEN4 High-Speed protocol codec", () => {
  it("builds the exact hardware calibration frame 55AA00170200010001E6", () => {
    const cal = buildHsCalibrateFrame();
    expect(toHex(cal)).toBe("55aa00170200010001e6");
    expect(() => verifyLrc(cal)).not.toThrow();
  });

  it("decodes active module bitmap and 85-taxel GEN4 auto-push payload accurately", () => {
    // Active slots: Ring-Tip (14) and Little-Tip (18) — real Board 1 hardware layout
    const bitmap = new Uint8Array([0x00, 1 << 6, 1 << 2, 0x00]);
    const active = parseActiveModules(bitmap);
    expect(active).toEqual([14, 18]);
    expect(MODULE_NAMES[14]).toBe("Ring-Tip");
    expect(MODULE_NAMES[18]).toBe("Little-Tip");

    const countsBuf = new Uint8Array(56);
    countsBuf[14 * 2] = GEN4_TAXELS_PER_FINGER;
    countsBuf[18 * 2] = GEN4_TAXELS_PER_FINGER;
    const cfg = buildAutoPushConfig(
      bitmap,
      DATA_TYPE_RESULTANT | DATA_TYPE_DISTRIBUTED,
      countsBuf,
    );
    expect(cfg.hasResultant).toBe(true);
    expect(cfg.hasDistributed).toBe(true);
    expect(cfg.pointCounts).toEqual({ 14: 85, 18: 85 });

    const taxelsRing: Array<[number, number, number]> = Array.from(
      { length: 85 },
      (_, i) => [i % 2 === 0 ? -5 : 4, -2, i < 10 ? 12 : 0],
    );
    const taxelsLittle: Array<[number, number, number]> = Array.from(
      { length: 85 },
      (_, i) => [3, -6, i < 5 ? 20 : 0],
    );

    const payload = buildGen4Payload([
      { fx: -12, fy: 7, fz: 35, taxels: taxelsRing },
      { fx: 5, fy: -18, fz: 42, taxels: taxelsLittle },
    ]);
    const rawFrame = makeAutoPushFrame(payload, 0x00);

    const decoded = decodeAutoPushFrame(rawFrame, cfg);
    expect(decoded.errorCode).toBe(0);
    expect(decoded.modules["Ring-Tip"].resultantLsb).toEqual([-12, 7, 35]);
    expect(decoded.modules["Ring-Tip"].resultantN).toEqual([-1.2, 0.7, 3.5]);
    expect(decoded.modules["Ring-Tip"].nPoints).toBe(85);
    expect(decoded.modules["Ring-Tip"].distributedLsb[0]).toEqual([-5, -2, 12]);
    expect(decoded.modules["Ring-Tip"].distributedLsb[1]).toEqual([4, -2, 12]);

    expect(decoded.modules["Little-Tip"].resultantLsb).toEqual([5, -18, 42]);
    expect(decoded.modules["Little-Tip"].resultantN).toEqual([0.5, -1.8, 4.2]);
    expect(decoded.modules["Little-Tip"].distributedLsb[0]).toEqual([3, -6, 20]);
  });

  it("rejects corrupted LRC checksums", () => {
    const req = buildHsRequest(HS_FC_READ, REG_VERSION, { dataLen: 15 });
    const bad = new Uint8Array(req);
    bad[bad.length - 1] ^= 0xff;
    expect(() => verifyLrc(bad)).toThrow(/LRC mismatch/);
  });

  it("reassembles fragmented USB-CDC chunks and resyncs past noise/corrupt frames", () => {
    const payload = buildGen4Payload([
      {
        fx: -3,
        fy: 2,
        fz: 19,
        taxels: Array.from({ length: 85 }, () => [0, 0, 5] as [number, number, number]),
      },
    ]);
    const frame1 = makeAutoPushFrame(payload, 0);
    const corrupt = new Uint8Array(frame1);
    corrupt[corrupt.length - 1] ^= 0x55;
    const frame2 = makeAutoPushFrame(payload, 0x17);
    const resp = makeHsResponse(HS_FC_READ, REG_DATA_TYPE, new Uint8Array([0x03]));

    const combined = new Uint8Array([
      0xde,
      0xad,
      ...frame1,
      ...corrupt,
      ...resp,
      ...frame2,
    ]);

    const framer = new HighSpeedFrameFramer();
    const out = [];
    // Feed in awkward 7-byte slices to test arbitrary chunk boundaries
    for (let i = 0; i < combined.length; i += 7) {
      out.push(...framer.push(combined.subarray(i, i + 7)));
    }

    expect(out.length).toBe(3);
    expect(out[0].kind).toBe("auto_push");
    expect(out[1].kind).toBe("hs_response");
    expect(out[2].kind).toBe("auto_push");
    if (out[2].kind === "auto_push") {
      expect(out[2].packet.errorCode).toBe(0x17);
    }
    expect(framer.droppedCorruptFrames).toBeGreaterThanOrEqual(1);
  });

  it("completes full Web Serial handshake and resilient 0x17 streaming on mock SerialPortLike", async () => {
    const bitmap = new Uint8Array([0x04 | 0x40, 0x00, 0x00, 0x00]); // Thumb-Tip (2), Index-Tip (6)
    const counts = new Uint8Array(56);
    counts[2 * 2] = 85;
    counts[6 * 2] = 85;
    const versionBytes = new TextEncoder().encode("ADAPTER_FW02.40");

    const samplePayload = buildGen4Payload([
      {
        fx: 4,
        fy: -2,
        fz: 24,
        taxels: Array.from({ length: 85 }, (_, i) => [0, 0, i < 8 ? 10 : 0]),
      },
      {
        fx: -3,
        fy: 1,
        fz: 22,
        taxels: Array.from({ length: 85 }, (_, i) => [0, 0, i < 8 ? 9 : 0]),
      },
    ]);

    let rxController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const readable = new ReadableStream<Uint8Array>({
      start(ctrl) {
        rxController = ctrl;
      },
    });

    const txLog: Uint8Array[] = [];
    const writable = new WritableStream<Uint8Array>({
      write(chunk) {
        txLog.push(new Uint8Array(chunk));
        if (chunk.length >= 8 && chunk[0] === 0x55 && chunk[1] === 0xaa) {
          const fc = chunk[3];
          const reg = chunk[4] | (chunk[5] << 8);
          if (fc === HS_FC_READ && reg === REG_VERSION) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_VERSION, versionBytes));
          } else if (fc === HS_FC_READ && reg === REG_ACTIVE_BITMAP) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_ACTIVE_BITMAP, bitmap));
          } else if (fc === HS_FC_READ && reg === REG_DATA_TYPE) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_DATA_TYPE, new Uint8Array([0x03])));
          } else if (fc === HS_FC_READ && reg === REG_POINT_COUNTS) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_POINT_COUNTS, counts));
          } else if (fc === HS_FC_CALIBRATE) {
            rxController?.enqueue(makeHsResponse(HS_FC_CALIBRATE, 0x0002, new Uint8Array([0x00])));
          } else if (fc === HS_FC_WRITE && reg === REG_AUTO_PUSH && chunk[8] === 0x01) {
            // Emit first frame with GEN4 warning 0x17 and second healthy frame (resilient gateway test)
            rxController?.enqueue(makeAutoPushFrame(samplePayload, 0x17));
            rxController?.enqueue(makeAutoPushFrame(samplePayload, 0x00));
          }
        }
      },
    });

    const fakePort: SerialPortLike = {
      readable,
      writable,
      async open() {},
      async close() {},
      getInfo() {
        return { usbVendorId: 0x28e9, usbProductId: 0x018a };
      },
    };

    const board = new HighSpeedWebSerialBoard(fakePort, { responseTimeoutMs: 500 });
    await board.open();
    const info = await board.initialize();

    expect(info.firmware).toBe("ADAPTER_FW02.40");
    expect(info.generation).toBe(4);
    expect(info.fingerNames).toEqual(["Thumb-Tip", "Index-Tip"]);
    expect(info.pointCountsByFinger).toEqual({ "Thumb-Tip": 85, "Index-Tip": 85 });

    await board.hardwareCalibrate();

    const warnings: Array<{ msg: string; code?: number }> = [];
    const receivedFrames: Array<{ errorCode: number; fzThumb: number; isMock: boolean }> = [];

    await new Promise<void>(async (resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("Did not receive 2 frames")), 1000);
      await board.startStreaming({
        onWarning(msg, code) {
          warnings.push({ msg, code });
        },
        onFrame(sample) {
          receivedFrames.push({
            errorCode: sample.errorCode,
            fzThumb: sample.forcesN["Thumb-Tip"][2],
            isMock: sample.isMock,
          });
          if (receivedFrames.length === 2) {
            clearTimeout(timer);
            resolve();
          }
        },
      });
    });

    await board.close();

    expect(warnings.length).toBe(1);
    expect(warnings[0].code).toBe(0x17);
    expect(receivedFrames).toEqual([
      { errorCode: 0x17, fzThumb: 2.4, isMock: false },
      { errorCode: 0x00, fzThumb: 2.4, isMock: false },
    ]);
    // Verify resultant decoding helper matches low-byte signed/unsigned convention
    expect(decodeResultant6Bytes(fromHex("fe0005001900"))).toEqual([-2, 5, 25]);
    expect(parseHsResponse(makeHsResponse(HS_FC_READ, 0x0016, new Uint8Array([3]))).data[0]).toBe(3);
    expect(parseAutoPush(makeAutoPushFrame(samplePayload, 0)).errorCode).toBe(0);
  });

  it("handles stopStreaming -> hardwareCalibrate -> startStreaming (and calibrate while streaming) without poisoning streamClosed", async () => {
    const bitmap = new Uint8Array([0x04 | 0x40, 0x00, 0x00, 0x00]);
    const counts = new Uint8Array(56);
    counts[2 * 2] = 85;
    counts[6 * 2] = 85;
    const versionBytes = new TextEncoder().encode("ADAPTER_FW02.40");
    const samplePayload = buildGen4Payload([
      {
        fx: 2,
        fy: 1,
        fz: 15,
        taxels: Array.from({ length: 85 }, () => [0, 0, 4] as [number, number, number]),
      },
      {
        fx: -1,
        fy: 2,
        fz: 18,
        taxels: Array.from({ length: 85 }, () => [0, 0, 5] as [number, number, number]),
      },
    ]);

    // Real Web Serial ports expose a fresh ReadableStream after reader.cancel()!
    let rxController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const makeReadable = () =>
      new ReadableStream<Uint8Array>({
        start(ctrl) {
          rxController = ctrl;
        },
        cancel() {
          // Next access to port.readable returns a fresh stream, just like Chromium Web Serial
          currentReadable = makeReadable();
        },
      });
    let currentReadable = makeReadable();

    let calCount = 0;
    const writable = new WritableStream<Uint8Array>({
      write(chunk) {
        if (chunk.length >= 8 && chunk[0] === 0x55 && chunk[1] === 0xaa) {
          const fc = chunk[3];
          const reg = chunk[4] | (chunk[5] << 8);
          if (fc === HS_FC_READ && reg === REG_VERSION) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_VERSION, versionBytes));
          } else if (fc === HS_FC_READ && reg === REG_ACTIVE_BITMAP) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_ACTIVE_BITMAP, bitmap));
          } else if (fc === HS_FC_READ && reg === REG_DATA_TYPE) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_DATA_TYPE, new Uint8Array([0x03])));
          } else if (fc === HS_FC_READ && reg === REG_POINT_COUNTS) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_POINT_COUNTS, counts));
          } else if (fc === HS_FC_CALIBRATE) {
            calCount++;
            rxController?.enqueue(makeHsResponse(HS_FC_CALIBRATE, 0x0002, new Uint8Array([0x00])));
          } else if (fc === HS_FC_WRITE && reg === REG_AUTO_PUSH && chunk[8] === 0x01) {
            setTimeout(() => {
              rxController?.enqueue(makeAutoPushFrame(samplePayload, 0x00));
            }, 5);
          }
        }
      },
    });

    const fakePort: SerialPortLike = {
      get readable() {
        return currentReadable;
      },
      writable,
      async open() {},
      async close() {},
    };

    const board = new HighSpeedWebSerialBoard(fakePort, { responseTimeoutMs: 500 });
    await board.open();
    await board.initialize();

    let disconnectEvents = 0;
    const streamOneFrame = () =>
      new Promise<number>(async (resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Timed out waiting for stream frame")), 800);
        await board.startStreaming({
          onDisconnect() {
            disconnectEvents++;
          },
          onFrame(sample) {
            clearTimeout(timer);
            resolve(sample.forcesN["Thumb-Tip"][2]);
          },
        });
      });

    // Cycle 1: startStreaming -> stopStreaming -> hardwareCalibrate -> startStreaming
    expect(await streamOneFrame()).toBe(1.5);
    await board.stopStreaming();
    await board.hardwareCalibrate();
    expect(await streamOneFrame()).toBe(1.5);

    // Cycle 2: calibrate directly WHILE streaming -> startStreaming again
    await board.hardwareCalibrate();
    expect(await streamOneFrame()).toBe(1.5);

    await board.close();
    expect(calCount).toBe(2);
    expect(disconnectEvents).toBe(0);
  });

  it("skips 0x10 disable on a silent board and skips stray 0x10 write-ACKs packed in the same chunk as a read response", async () => {
    const bitmap = new Uint8Array([0x04 | 0x40, 0x00, 0x00, 0x00]);
    const counts = new Uint8Array(56);
    counts[2 * 2] = 85;
    counts[6 * 2] = 85;
    const versionBytes = new TextEncoder().encode("ADAPTER_FW02.40");
    const strayWriteAck = makeHsResponse(HS_FC_WRITE, REG_AUTO_PUSH, new Uint8Array([0x00]));

    let rxController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const readable = new ReadableStream<Uint8Array>({
      start(ctrl) {
        rxController = ctrl;
      },
    });

    const txFuncCodes: number[] = [];
    const writable = new WritableStream<Uint8Array>({
      write(chunk) {
        if (chunk.length >= 8 && chunk[0] === 0x55 && chunk[1] === 0xaa) {
          const fc = chunk[3];
          const reg = chunk[4] | (chunk[5] << 8);
          txFuncCodes.push(fc);
          if (fc === HS_FC_READ && reg === REG_VERSION) {
            // Pack a stale 0x10 write-ACK AND the 0x03 version response into the EXACT SAME USB chunk!
            const verResp = makeHsResponse(HS_FC_READ, REG_VERSION, versionBytes);
            const combined = new Uint8Array(strayWriteAck.length + verResp.length);
            combined.set(strayWriteAck, 0);
            combined.set(verResp, strayWriteAck.length);
            rxController?.enqueue(combined);
          } else if (fc === HS_FC_READ && reg === REG_ACTIVE_BITMAP) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_ACTIVE_BITMAP, bitmap));
          } else if (fc === HS_FC_READ && reg === REG_DATA_TYPE) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_DATA_TYPE, new Uint8Array([0x03])));
          } else if (fc === HS_FC_READ && reg === REG_POINT_COUNTS) {
            rxController?.enqueue(makeHsResponse(HS_FC_READ, REG_POINT_COUNTS, counts));
          }
        }
      },
    });

    const fakePort: SerialPortLike = {
      readable,
      writable,
      async open() {},
      async close() {},
    };

    const board = new HighSpeedWebSerialBoard(fakePort, { responseTimeoutMs: 500 });
    await board.open();
    const info = await board.initialize();

    expect(info.firmware).toBe("ADAPTER_FW02.40");
    expect(info.fingerNames).toEqual(["Thumb-Tip", "Index-Tip"]);
    // Silent board must NOT receive any 0x10 write during initialize()
    expect(txFuncCodes).not.toContain(HS_FC_WRITE);
    await board.close();
  });
});
