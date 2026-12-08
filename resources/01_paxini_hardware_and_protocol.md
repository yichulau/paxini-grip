# 01 — PaXini Tactile Sensor Hardware, Wire Protocol & Setup Reference

This guide consolidates verified hardware specifications, register maps, wire protocols, and real-world bring-up notes for the **PaXini PX-6AX GEN3** multidimensional tactile sensor family (and briefly covers the **DexH13 / DexH5** tactile hands).

> **Verification note:** Wire-protocol framing, register addresses, baud rates, force decoding rules, and the v1.0.11 OTA hang note below are cross-checked against `Jingyi-Z/paxini-sdk` (verified on real GEN3 hardware against official vendor scripts `Hand_UI.py` / `USB_UI.py` and *PaXini PX-6AX GEN3 Communication Board Communication Protocol V1.0.5*).

---

## 1. PaXini PX-6AX GEN3 Sensor Specifications

PaXini GEN3 sensors use **Hall-effect multidimensional tactile sensing (ITPU)** rather than optical gels (like GelSight/DIGIT). Key advantages for **bakery/food QA**:
- **True 3-axis force per taxel** (`Fx`, `Fy` shear + `Fz` normal) plus integrated resultant force.
- **High sensitivity down to ~0.01 N** (sensor hardware capability; GEN3 serial wire output quantizes at `0.1 N / LSB` on standard firmware — see §4).
- **No optical lighting drift or gel-tearing from bread crumbs/flour**, thin form factor, IP65-rated elastomer surface (can be wiped clean or wrapped in a thin food-safe nitrile/PE film — recalibrate zero offset after wrapping!).
- **High sampling rate** (~91 Hz auto-push on High-Speed board; ~176 Hz polling round-trip on Serial Converter board; internal chip sampling up to 1 kHz+ depending on bus).

### All 12 GEN3 Sensor Variants

Every GEN3 variant has a **unique distributed point count**, allowing automatic variant identification on the High-Speed Communication Board:

| Sensor Model | Vendor Part Code | Class | Geometry / Form Factor | Grade | Diameter | Distributed Points | Best For Bread QA |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `PX6AX-GEN3-MC-M2020-Elite` | `PXSR-STDMC03A` | MC | Palm (20×20 mm) | Elite | — | 9 | Coarse flat press |
| `PX6AX-GEN3-IP-S1610-Elite` | `PXSR-STDIP03B` | IP | Finger pad (16×10 mm) | Elite | — | 25 | Narrow parallel jaw |
| `PX6AX-GEN3-DP-S1813-Elite` | `PXSR-STDDP03F` | DP | Fingertip | Elite | 13 mm | 31 | Compact finger |
| `PX6AX-GEN3-DP-S1813-Core` | `PXSR-STDDP03D` | DP | Fingertip | Core | 13 mm | 51 | Compact finger |
| `PX6AX-GEN3-DP-S2015-Elite` | `PXSR-STDDP03G` | DP | Fingertip | Elite | 15 mm | 52 | **Great all-rounder / SO-101 jaw** |
| `PX6AX-GEN3-IP-M2324-Core` | `PXSR-STDIP03A` | IP | Finger pad (23×24 mm) | Core | — | 68 | **Flat parallel gripper jaw** |
| `PX6AX-GEN3-CP-M3025-Core` | `PXSR-STDCP03B` | CP | Finger pad (30×25 mm) | Core | — | 77 | **Wide flat bread probe** |
| `PX6AX-GEN3-DP-S3013-Core` | `PXSR-STDDP03E` | DP | Integrated tip + pad | Core | 13 mm | 96 | Articulated robotic finger |
| `PX6AX-GEN3-DP-S2716-Core` | `PXSR-STDDP03C` | DP | Fingertip | Core | 16 mm | 116 | High-density fingertip |
| `PX6AX-GEN3-DP-M2826-Omega` | `PXSR-STDDP03B` | DP | Fingertip | Omega | 26 mm | 127 | **Large dome — ideal for loaf probing** |
| `PX6AX-GEN3-DP-L3530-Omega` | `PXSR-STDDP03A` | DP | Fingertip | Omega | 30 mm | 135 | **Best spatial crumb uniformity map** |
| `PX6AX-GEN3-CP-L5325-Omega` | `PXSR-STDCP03A` | CP | Finger pad (53×25 mm) | Omega | — | 239 | **Max coverage flat gripper pad** |

> Machine-readable table is stored in [sensor_registry.json](sensor_registry.json). Per-point `(x, y, z)` mm coordinates ship in the vendor zip (`§06` XLSX files) and as JSON inside `Jingyi-Z/paxini-sdk/paxini_sdk/data/`.

### PaXini Dexterous Hands (If Your Hackathon Provides a Full Hand)
- **DexH13**: 4 fingers, 16 DoF (13 active + 3 passive), 1,140 ITPU tactile units (3,420 channels), 8 MP hand-eye RGB camera, 5 kg payload, EtherCAT / Modbus interface.
- **DexH5**: 4-finger compact tactile dexterous hand with multidimensional sensing and adaptive grip.

---

## 2. Communication Boards Comparison

GEN3 sensors connect to your PC via one of three vendor communication boards:

| Board | Vendor Model / Type | Interface & Baud | Protocol Style | Typical Rate | Multi-Sensor? | Auto-Detects Variant? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **High-Speed Communication Board** | e.g. `PXSR-STDOTO4B` | USB-Serial (CH340), **921600 8N1** | 16-bit registers + **Auto-Push stream** (`AA 56`) | **~91 Hz** (Python SDK) | Up to 28 module slots | **Yes** (reads point count at `0x0030`) |
| **Serial Converter Board** | Single-channel USB board | USB-Serial (CH340), **921600 8N1** | 32-bit `fin_master` **Request/Response** | **~176 Hz** (length-based read) | 1 sensor only | **No** (must pass part code / `n_points`) |
| **10-Channel SPI Hub** | Multi-channel SPI hub | 5V USB / SPI | Channel-addressed SPI/UART | High | Up to 10 tiles | Via channel config / vendor C examples |

---

## 3. Byte-Exact Wire Protocol Summary

### Checksum (LRC)
Both USB-serial protocols end with a 1-byte **LRC (Longitudinal Redundancy Check)**:
```python
def lrc(data: bytes) -> int:
    return ((~(sum(data) & 0xFF)) + 1) & 0xFF
```
Sum all preceding frame bytes modulo 256, take two's complement, keep low byte.

### A. High-Speed Communication Board Protocol
- **Serial config:** `921600` baud, 8 data bits, no parity, 1 stop bit (`8N1`), no flow control.
- **Request frame (`Host -> Board`):**
  ```text
  55 AA | 00 | FC | RR_lo RR_hi | LN_lo LN_hi | <data...> | LRC
  ```
  - `FC = 0x03` (Read register), `FC = 0x10` (Write register), `FC = 0x17` (Zero Calibration).
- **Normal response head:** `AA 55`
- **Auto-push stream frame head:** `AA 56`

**Key Register Map (16-bit little-endian addresses):**

| Register | Size | Access | Meaning |
| :--- | :--- | :--- | :--- |
| `0x0000` | 15 B | R | Firmware version (ASCII) |
| `0x0010`–`0x0013` | 4 B | R | Active module bitmap (28 slots: Thumb 0–3, Index 4–7, Middle 8–11, Ring 12–15, Little 16–19, Palm 20–27) |
| `0x0016` | 1 B | R/W | Auto-push data-type bitmask (bit 0 = resultant force, bit 1 = distributed force grid) |
| `0x0017` | 1 B | W | Auto-push control (`0x01` = enable stream, `0x00` = disable stream) |
| `0x0022` | 1 B | W | System reset (`0x01` reboots board) |
| `0x0023` | 1 B | R | Total error code |
| `0x0030`–`0x0067` | 56 B | R | Point count per module (28 × uint16 LE; e.g., `52` for `DP-S2015-Elite`) |
| `0x0500` | 168 B | R | Resultant force window (28 modules × 6 bytes) |
| `0x1000`–`0x3FFF` | varies | R | Per-module distributed force buffers (`point_count * 3` usable bytes each) |

**Exact Zero-Calibration Frame (matches vendor GUI `标定` button):**
```text
55 AA 00 17 02 00 01 00 01 E6
```

### B. Single-Channel Serial Converter Board (`fin_master`)
- **Serial config:** `921600` baud, `8N1`.
- **Request frame (`Host -> Board`):**
  ```text
  55 AA | LL_lo LL_hi | DD | 00 | FC | AA0 AA1 AA2 AA3 | LN_lo LN_hi | <data...> | LRC
  ```
  - `LL`: total frame length minus 5 (uint16 LE)
  - `DD`: device ID (typically `0x01`)
  - `FC`: `0x79` calibration (write), `0x7B` force (set bit 7 -> `0xFB` to read), `0x7A` OTA enter, `0x78` OTA write
- **Response head:** `AA 55`, includes a status byte (`0x00` = `ERR_SUC`, `0x02` = `ERR_VERIFY` LRC fail, `0x07` = `ERR_DATA_NONE`).
- **Important:** No auto-push mode and no point-count register — poll in a tight loop and supply `n_points` for your sensor SKU.

---

## 4. Force Decoding Rules (Critical!)

Verified against vendor `Hand_UI.py` and `USB_UI.py`:
- **Resultant force (6 bytes per module):** `[Fx_lo, Fx_hi, Fy_lo, Fy_hi, Fz_lo, Fz_hi]`
  - Only the **low bytes** (`buf[0]`, `buf[2]`, `buf[4]`) are used in standard GEN3 payloads.
  - `Fx`, `Fy`: **signed `int8`** (`-128 .. +127`) -> shear range `-12.8 N .. +12.7 N`
  - `Fz`: **unsigned `uint8`** (`0 .. 255`) -> normal range `0.0 N .. 25.5 N`
- **Distributed force (3 bytes per taxel):** `[Fx_lo, Fy_lo, Fz_lo]`
  - Same signed/unsigned rule (`Fx, Fy` signed `int8`; `Fz` unsigned `uint8`).
- **Physical scale:** **`0.1 N` per LSB** on all three axes (`force_N = raw_count * 0.1`).

> **Bread QA Implication:** Because each LSB is `0.1 N`, a soft bun pressed to `2.0 N` spans 20 discrete resultant steps — **combine resultant force with the sum/distribution across all 52–239 taxels and multi-frame temporal smoothing (Savitzky-Golay / EMA)** to achieve high-resolution firmness and springiness curves!

---

## 5. OS & Driver Setup Checklist

### Linux (Ubuntu 22.04 / 24.04)
```bash
# 1. Check detected USB-serial port after plugging in
ls -l /dev/ttyUSB* /dev/ttyACM*
dmesg | tail -n 20

# 2. Grant serial port permissions (quick hackathon fix)
sudo chmod 666 /dev/ttyUSB0   # or /dev/ttyACM0

# Permanent fix (log out & back in after):
sudo usermod -aG dialout "$USER"
```

### macOS
- Install CH340 driver if `/dev/cu.usbserial-*` does not appear (`ls /dev/cu.*`).
- Always prefer `/dev/cu.usbserial-XXXX` (non-blocking) over `/dev/tty.*`.

### Windows 10/11
- Install CH340 USB-to-UART driver (or run `pxsr-gen3-win-x64-1.0.7_Release.exe` as Admin to register the WHQL driver).
- Find port number under **Device Manager -> Ports (COM & LPT)** (e.g., `COM7`).

---

## 6. Known Gotchas & Troubleshooting

1. **Vendor Windows App `pxsr-gen3` v1.0.11 Auto-OTA Hang:**
   - Opening the port in v1.0.11 can auto-trigger a firmware update (`发送升级命令`) that never gets ACKed, freezing the Electron UI while holding the COM port.
   - **Fix:** End `pxsr-gen3` in Task Manager, unplug USB for 5 s, replug, and either use **Python `paxini-sdk` directly** (recommended!) or downgrade to `pxsr-gen3-win-x64-1.0.7_Release.exe`.
2. **Mechanical Mounting & Ribbon Cable Safety:**
   - Maintain a **≥ 5 mm bend radius** on the FPC ribbon cable; never crease it sharply.
   - Hand-tighten M2 screws only — overtightening warps the substrate and creates fake baseline pressure offsets.
   - **Recalibrate zero baseline (`calibrate()`)** after every remount, orientation change, or after wrapping the fingertip in food-safe film!
3. **Food-Safe Wrapping for Bread Testing:**
   - If testing edible bread for judges, stretch a thin, unwrinkled **nitrile glove fingertip or thin PE food wrap** tightly over the sensor dome and run `calibrate()` while unloaded. Avoid thick foam/silicone sleeves because they add their own hysteresis and mask the bread's viscoelasticity.
4. **Serial Read Rate Drops:**
   - On Linux/macOS, USB-serial latency timers default to 16 ms on some bridges (`FTDI`). If polling feels slow, verify port latency (`cat /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`) and set to `1` ms if applicable.
