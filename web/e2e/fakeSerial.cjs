// Injected via page.addInitScript by e2e/smoke.cjs: emulates a PaXini GEN4 High-Speed board on navigator.serial.
// Test-only mock (never shipped). Exposes window.__glove to drive pinches, unplug and replug.
(() => {
  const RESP = [0xaa, 0x55];
  const lrc = (bytes) => {
    let s = 0;
    for (const b of bytes) s = (s + b) & 0xff;
    return (~s + 1) & 0xff;
  };
  const hsResp = (fc, reg, data) => {
    const out = new Uint8Array(8 + data.length + 1);
    out[0] = RESP[0]; out[1] = RESP[1]; out[2] = 0; out[3] = fc;
    out[4] = reg & 0xff; out[5] = (reg >> 8) & 0xff;
    out[6] = data.length & 0xff; out[7] = (data.length >> 8) & 0xff;
    out.set(data, 8);
    out[8 + data.length] = lrc(out.subarray(0, 8 + data.length));
    return out;
  };
  const autoPush = (payload, err = 0) => {
    const len = payload.length + 1;
    const out = new Uint8Array(6 + payload.length + 1);
    out[0] = 0xaa; out[1] = 0x56; out[2] = 0; out[3] = len & 0xff; out[4] = (len >> 8) & 0xff; out[5] = err;
    out.set(payload, 6);
    out[6 + payload.length] = lrc(out.subarray(0, 6 + payload.length));
    return out;
  };

  const bitmap = new Uint8Array([0x04 | 0x40, 0, 0, 0]); // Thumb-Tip (2) + Index-Tip (6)
  const counts = new Uint8Array(56); counts[4] = 85; counts[12] = 85;
  const version = new TextEncoder().encode("ADAPTER_FW02.40");

  const state = { fz: 0, pinch: null, frames: 0 };
  const listeners = { connect: [], disconnect: [] };

  function currentForce(now) {
    if (state.pinch) {
      const dt = (now - state.pinch.t0) / 1000;
      if (dt <= state.pinch.dur) return state.pinch.peak * Math.sin((dt / state.pinch.dur) * Math.PI);
      state.pinch = null;
    }
    return state.fz;
  }

  function payload(now) {
    const f = currentForce(now);
    const buf = new Uint8Array(2 * (6 + 85 * 3));
    let off = 0;
    for (let k = 0; k < 2; k++) {
      const fz = Math.max(0, Math.min(250, Math.round(f * 10 * (k === 0 ? 1 : 0.92))));
      buf[off] = Math.round(f * 3) & 0xff; buf[off + 2] = 1; buf[off + 4] = fz; off += 6;
      for (let i = 0; i < 85; i++) {
        const active = f > 0.05 && i < 34;
        buf[off] = active ? 2 : 0; buf[off + 1] = 0;
        buf[off + 2] = active ? Math.min(255, Math.round(f * 6) + (i % 3)) : (i % 2); // small resting offsets
        off += 3;
      }
    }
    return buf;
  }

  function makePort() {
    let ctrl = null;
    let timer = null;
    const port = {
      readable: null,
      writable: null,
      _alive: true,
      getInfo: () => ({ usbVendorId: 0x28e9, usbProductId: 0x018a }),
      async open() {
        if (!port._alive) throw Object.assign(new Error("Failed to open serial port."), { name: "NetworkError" });
        port.readable = new ReadableStream({ start(c) { ctrl = c; } });
        port.writable = new WritableStream({
          write(chunk) {
            if (!port._alive || chunk.length < 8 || chunk[0] !== 0x55 || chunk[1] !== 0xaa) return;
            const fc = chunk[3];
            const reg = chunk[4] | (chunk[5] << 8);
            if (fc === 0x03 && reg === 0x0000) ctrl.enqueue(hsResp(0x03, reg, version));
            else if (fc === 0x03 && reg === 0x0010) ctrl.enqueue(hsResp(0x03, reg, bitmap));
            else if (fc === 0x03 && reg === 0x0016) ctrl.enqueue(hsResp(0x03, reg, new Uint8Array([3])));
            else if (fc === 0x03 && reg === 0x0030) ctrl.enqueue(hsResp(0x03, reg, counts));
            else if (fc === 0x10 && reg === 0x0017) {
              if (chunk[8] === 0x01 && !timer) {
                timer = setInterval(() => {
                  if (!port._alive) return;
                  state.frames++;
                  try { ctrl.enqueue(autoPush(payload(performance.now()))); } catch {}
                }, 11);
              } else if (chunk[8] === 0x00 && timer) {
                clearInterval(timer); timer = null;
              }
            }
          },
        });
      },
      async close() {
        if (timer) { clearInterval(timer); timer = null; }
      },
      _unplug() {
        port._alive = false;
        if (timer) { clearInterval(timer); timer = null; }
        try { ctrl && ctrl.error(Object.assign(new Error("The device has been lost."), { name: "NetworkError" })); } catch {}
      },
    };
    return port;
  }

  let ports = [makePort()];
  const serial = {
    async requestPort() { return ports[ports.length - 1]; },
    async getPorts() { return ports.filter((p) => p._alive); },
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    removeEventListener(type, fn) { listeners[type] = (listeners[type] || []).filter((f) => f !== fn); },
  };
  Object.defineProperty(navigator, "serial", { value: serial, configurable: true });

  window.__glove = {
    setForce(n) { state.fz = n; },
    pinch(peak = 2.5, dur = 1.0) { state.pinch = { t0: performance.now(), peak, dur }; },
    unplug() {
      const p = ports[ports.length - 1];
      p._unplug();
      for (const fn of listeners.disconnect || []) fn({ target: p });
    },
    replug() {
      const p = makePort();
      ports.push(p);
      for (const fn of listeners.connect || []) fn({ target: p });
    },
    frames() { return state.frames; },
  };
})();
