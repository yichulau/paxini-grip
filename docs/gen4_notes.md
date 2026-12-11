# Paxini PX6AX GEN4: what we know, what we guess, and how to find out fast

## 0. Verified on Hardware (11 Dec 2026)
Real-bench bring-up on macOS 26.5 (arm64) resolved the biggest Day-1 protocol unknowns:
- **USB interface:** Native USB CDC-ACM (`Paxini__Adapter`, Manufacturer `PaxiniAdapte3`, USB VID:PID `28E9:018A`, GigaDevice MCU) — enumerates on macOS as `/dev/cu.usbmodem*` (**no CH340/WCH driver needed**).
  - **Cable gotcha:** 5A e-marked USB-C PD charging cables fail USB2 enumeration (board LED lights up via CC power, but zero USB devices appear). Always use a verified USB data cable (or USB-A→USB-C via hub/adapter).
- **Protocol & SDK:** Works **out of the box** with `paxini-sdk` (`HighSpeedHandBoard` @ 921600 baud) — `paxini-grip sniff` is not required for this board!
- **Firmware:** `ADAPTER_FW02.40`
- **Active modules & taxels:** 2 active fingertips (`Ring-Tip`, `Little-Tip`), **85 distributed-force taxels each**, data-type `0x0016 = 0x03` (resultant + distributed).
- **Calibration & rate:** `hand.calibrate()` succeeds cleanly (baseline zeroes to `0.0 N`); auto-push streams at **~91 Hz** (455 frames / 5.0 s).
- **Rerun visualization:** Stock `paxini-rerun` only bundles GEN3 point counts (no 85-pt layout), so use `scripts/paxini_live_rerun.py --calibrate` (split 2-finger 3D fingertip view) or pass `--sensor-part PXSR-STDDP03E` to `paxini-rerun`.
- **Still to verify on bench:** Exact N/LSB force scale (press a known 100 g / 200 g mass to check 0.1 N/LSB vs 0.05 N/LSB) and real 85-point taxel coordinate sheet (`PX6AX-GEN4-DP-S2015-Elite.xlsx`) if obtained from Paxini.

---

*Original research notes (2026-12-09) kept below for reference.*
*The user's hardware is **GEN4** (black dome fingertip on a cable + ~40 mm black aluminium
board, `SN:Y238T01084`). The whole repo was first written against GEN3; this branch adds GEN4 support **as far as the
public evidence allows** and a tool (`paxini-grip sniff`) to settle the rest on day one.*

Legend: **[V]** = vendor page · **[3P]** = third party with a real GEN4 sensor · **[G3]** = GEN3 manual (GEN4 reported compatible) ·
**[GUESS]** = our assumption · **[?]** = unknown.

## 1. Facts

### Product family [V] — https://www.paxini.com/en/ax/gen4 (`/cn/ax/gen4`)
* "GEN4 FUSE" chip, native 6D; sensing + compute + communication in one module; 1 MHz internal sampling,
  **max output 1000 Hz\***; 30 taxels/cm²; min detectable 0.005 N\*; normal 0-25 N, tangential ±10 N
  (customisable to 300 N+); 3-5 V; IP68; >10 M cycles\*; module as thin as 1.9-2 mm; "fully compatible with the GEN3
  lineup". (\* = footnoted vendor figures.)
* 19 model names (Superior / Elite / Omega / Core / Neuron / Gripper). Full list in `paxini_grip/registry.py`
  (`paxini-grip sensors --sensor-gen 4`). Dimensions are in the model name; **taxel counts are not on the page.**
* The GEN4 user manual exists (published 2026-09-07; V1.0.5 in the box) but is login-gated:
  https://www.sekorm.com/doc/604756078.html . Only a 2-page preview is public. **We did not read it.**

### Output rate caveat [3P] — https://github.com/m-va/EnchantingHand (`electronics/README.md`)
* The manual gives **83.3 Hz** for the DP-S2015-Elite (same as GEN3). Paxini told that author (Nov 2026): 1000 Hz is a
  *custom* spec, resultant-force-only, hotter and less accurate. **Plan on ~83 Hz.** (The rig's ~80 Hz assumption stays valid.)

### Register map + SPI framing [3P] — same repo, `software/README.md` ("Sensor communication"), `software/hand_firmware/Paxini.h`
Tested by the author on real GEN4 DP-S2015-Elite sensors from a Teensy over **SPI** (the bare sensor, DF53 8-pin connector):

| item | GEN4 DP-S2015-Elite | GEN3 |
|---|---|---|
| taxels | **85** | 52 |
| taxel block | addr **1038**, 255 B = 85 × (Fx int8, Fy int8, Fz uint8) | addr 1038, 156 B |
| resultant | addr **20050**, 6 B = Fx, Fy, Fz **int16 LE, 0.05 N/LSB, pressing = negative Fz** | addr 1008, 3 B int8/int8/uint8, 0.1 N/LSB |
| read | `0xFB, addr16 LE, len16 LE` → wait ≥25 µs → status, data, CRC8 | same |
| zero | write `0x79, addr=3, len=1, data=1` | same |
| CRC8 | table-driven, init 0xFF (table = high bytes of the Modbus CRC-16 table; `paxini_crc8`) | same |
| SPI | mode 3, MSB first, 1 MHz works; chip-select = CS3/CS2/CS1 = 0/1/1 | same |
| connector | DF53-8S-0.6H: 1 SCLK 2 GND 3 MOSI 4 VDD 5 MISO 6 CS1 7 CS2 8 CS3 (cable flips 1<->8) | same |

GEN4 and GEN3 "differ only in the resultant force and the number of taxels" (that author). The taxel force scale of
GEN4 (0.1 N/LSB as GEN3?) is **not** stated → [GUESS].

### Other third-party facts
* `PX6AX-GEN4-GR-M2824-Gripper` has **135** taxels (28.75 × 24.02 × 6 mm): coordinates exported from Paxini data in
  https://github.com/langxin11/adaptive_tactile_gripper_description (`config/sensors/paxini_m2824.yaml`). Torque unit in the
  "protocol" is N·mm per that repo's docs.
* Paxini's bundle ships the per-model taxel coordinate sheets (e.g. `PX6AX-GEN4-DP-S2015-Elite.xlsx`, folder
  "Coordinates of Taxels") – **ask for / load this**; our heatmap uses an approximate disc until then.
* Serial/USB boards: TorqueMicro lists the single-channel serial converter for GEN3 *and* GEN4
  (https://torquemicro.com/collections/paxini-tech-sensor); mall page: https://mall.paxini.com/product/itpu/6a7eb70240ca54a2f80e8bb1/ .
  Robotuo notes GEN4 baud rate/protocol/pinout are unpublished: https://www.robotuo.com/robots/dbdcad4d-e138-4cca-8e82-c575e538fcbe/ .

### Bare sensor interfaces [G3] — GEN3 manual https://ae01.alicdn.com/kf/Sb3bb102e88c14079845f912544c3a4aeV.pdf (sections 5.2-5.4)
The sensor itself picks its protocol at power-up from CS3/CS2/CS1: **111 = SPI, 000 (or unconnected) = UART**, 001 = I²C.
GEN3 UART = **921600 8N1**, request `55 AA …` / response `AA 55 …`, LRC (this repo's `SerialBoard`). The PC tool is `pxsr-gen3`
(board selector: SPI 10-way box / USB single-channel serial board / HAND high-speed board); a GEN4 equivalent is presumably shipped
with the GEN4 bundle.

### SDK support
* **paxini-sdk** (Jingyi-Z, https://github.com/Jingyi-Z/paxini-sdk, PyPI 0.1.0): **GEN3 only** by its own description; no GEN4 strings
  anywhere. Resultant at 1008 / 3 bytes would decode the wrong register on GEN4. The repo refuses `--sensor-backend paxini-sdk` with GEN4.
* **In-house SDK** (this repo): GEN3 verified; GEN4 added in this branch (see §3), unverified over UART.
* No official GEN4 SDK/GitHub from Paxini found (searched GitHub incl. code search for `PX6AX-GEN4`, PyPI, the GEN4 page,
  CSDN/Zhihu/Bilibili via web search). Official GEN4 upper-computer software exists inside the product bundle (not public).

## 2. Unknown (do not trust anything below until day one)
* [?] What the user's ~40 mm board is: a USB serial adapter, a GEN4 high-speed board, or a bare breakout. From the photo
  description: ZIF/FPC for the sensor flex + white JST (likely power/UART or USB) + 2 mounting holes. **If the white JST is plain
  UART (3.3 V), you need a USB-UART adapter.**
* [GUESS] GEN4 on the USB boards still talks GEN3 framing: 921600 8N1, `55 AA` request / `AA 55` response, LRC, fin_master
  32-bit addresses, with the GEN4 registers above. The UART register addressing may equally be 16-bit (as on SPI) or different.
* [GUESS] taxel scale 0.1 N/LSB, Fx/Fy/Fz types as GEN3.
* [?] Taxel counts of the other 17 GEN4 models; real taxel coordinates; torque register; auto-push format of a GEN4 high-speed board;
  whether 1 kHz needs a firmware option.

## 3. What this branch adds
| piece | where | status |
|---|---|---|
| `--sensor-gen {3,4}` (also env `PAXINI_SENSOR_GEN`) on `run/panel/features/mock-dataset/dashboard/demo/smoke/record/sensors` | `cli.py`, `gen.py` | switch works; GEN4 hardware path unverified |
| GEN4 model registry (19 models, 2 with known counts) | `registry.py` | list [V]; counts [3P] |
| GEN4 resultant decode (int16, 0.05 N, sign flip), CRC8, SPI frame builders | `protocol.py` | [3P] on SPI |
| `SerialBoard(generation=4)`: resultant@20050 + 85 taxels | `boards.py` | **assumes UART carries the same registers** |
| 85-taxel readers / mock / dataset / dashboard | `sensor.py`, `bread_model.py`, `taxels.py`, `sync.py`, `dashboard.py` | mock verified; taxel coordinates **approximate** |
| `paxini-grip sniff` | `sniff.py` | the day-one tool |
| Fake GEN4 device (for dry runs and tests) | `mock_gen4.py` | models our assumptions only |

Mock behaviour with `--sensor-gen 4`: 85 taxels, resultant quantised to 0.05 N and clamped to 25 N / ±10 N, taxels 0.1 N, the
same bread physics. The GEN3 path is byte-for-byte unchanged (all 33 original tests still pass).

## 4. Day-one checklist (the GEN4 board arrives on the bench)
1. **Photograph** the board both sides + read the silkscreen (connector names TX/RX/5V/GND, "USB"?). Note the SN `Y238T01084` and the
   model printed on the sensor flex. Ask the Paxini contact for the **GEN4 manual V1.0.5 and the bundle** (taxel xlsx + upper computer).
2. **Run Paxini's own tool first** (from the bundle) to prove the hardware and learn the COM settings; leave it screenshotting the baud rate.
3. Power 3-5 V. USB board: plug in, `paxini-grip list`. Bare UART header: use a 3.3 V USB-UART adapter, TX↔RX crossed, common GND; **don't** tie CS pins high (UART needs CS3/CS2/CS1 low/open at power-up).
4. `paxini-grip sniff --port <PORT> --listen 2` (tries 14 bauds, passive + read-only probes; nothing is ever written to registers).
   Read the `BEST:` line and the `advice`. Keep `data/sniff/<timestamp>/` (raw `.bin` + `sniff.log`): if it says "unknown protocol" send us that folder.
   Offline: `paxini-grip sniff --analyze rx_921600.bin`. Dry run without hardware: `paxini-grip sniff --fake`.
5. If valid frames: `paxini-grip smoke --board serial --sensor-gen 4 --port <PORT> --baud <BEST> --duration 5` → press with a finger, check Fz>0 grows, 85 pts, ~83 Hz.
   (Auto-push frames → `--board high-speed`.) Record a 10 s zero-load capture (`record`) to measure the noise floor and taxel LSB.
6. Verify the **assumed** items and write them into `gen.py` (`GEN4_FACTS`): taxel scale (press a known 100 g/200 g mass: 0.98 N/1.96 N), sign of taxel Fz, whether `calibrate` (write 0x79 @3) works over UART, true output rate.
7. Load the real taxel coordinates from the bundle xlsx (replace the approximate disc in `taxels.py`).
8. Then `paxini-grip run tpa --sensor-gen 4 --rig-port … --sensor-port <P1>,<P2>,<P3> --sensor-board serial` (one board per fingertip) and the usual rig bring-up in `docs/demo_runbook.md`.
