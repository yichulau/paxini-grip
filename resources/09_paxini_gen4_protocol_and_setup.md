# 09 — PaXini PX6AX GEN4 Official Protocol, Models & Setup Reference

Extracted directly from the two official PaXini GEN4 manuals downloaded from `https://paxini.com/cn/developer` and archived in [manuals/](manuals/):
- [PX6AX_GEN4_Tactile_Sensor_User_Manual.pdf](manuals/PX6AX_GEN4_Tactile_Sensor_User_Manual.pdf) (30 pages)
- [PX6AX_GEN4_Gripper_Tactile_Sensor_User_Manual.pdf](manuals/PX6AX_GEN4_Gripper_Tactile_Sensor_User_Manual.pdf) (20 pages)

---

## 1. Critical GEN4 vs. GEN3 Differences (Why This Matters!)

If you use a GEN3 script on a GEN4 sensor, your resultant force reads the **wrong address** and **wrong scale**! Here are the exact differences verified from the official GEN4 manual:

| Parameter | PX6AX GEN3 | **PX6AX GEN4 (Your Hardware!)** |
| :--- | :--- | :--- |
| **UART Settings** | `921600` baud, `8N1`, no flow control | `921600` baud, `8N1`, no flow control *(same)* |
| **UART Framing** | `55 AA \| LL LL \| DD \| 00 \| FC \| AA0..3 \| LN LN \| data \| LRC` | **Exact same framing!** |
| **Default Device ID (`DD`)** | `0x01` | **`0x03` for Fingertip (`DP`)**, `0x02` for Middle Pad (`IP`), `0x01` for Proximal (`CP`) / Palm (`MC`) |
| **Resultant Force Register** | `0x03F0` (1008), 3 bytes (`int8/int8/uint8`) | **`0x4E52` (`20050–20055`), 6 bytes (3 × 16-bit LE!)** |
| **Resultant Force Resolution** | `0.1 N / LSB` | **`0.05 N / LSB` (2× finer sensitivity for soft bread!)** |
| **Distributed Grid Register** | `0x040E` (1038), `N × 3` bytes (`int8/int8/uint8`) | **`0x040E` (`1038`), `N × 3` bytes** *(same addr, MORE taxels!)* |
| **Zero Calibration** | `FC=0x79`, addr `3`, write `0x01` | `FC=0x79`, addr `3`, write `0x01` *(same)* |
| **Internal Refresh Rate** | ~91–176 Hz | **83.3 Hz** internal force update |
| **Protection / Temp** | IP65, 0–50 °C | **IP50**, 0–50 °C (3–5 V, 150–400 mA), >10M cycles |

---

## 2. Complete PX6AX GEN4 Sensor Lineup (Measure Yours with a Ruler to Identify!)

| Series | Model | Region | Dimensions (mm) | Taxels | Default UART ID |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **Superior** | `PX6AX-GEN4-DP-S1510-Superior` | Fingertip | 15 × 10 × 7 | **60** | `3` |
| **Superior** | `PX6AX-GEN4-U-M3323-Superior` | Finger Pad (4-pin UART) | 33 × 23 × 15 | **126** | `2` |
| **Superior** | `PX6AX-GEN4-MC-M2723-Superior` | Palm | 27 × 23 × 2 | **143** | `1` |
| **Elite** | `PX6AX-GEN4-DP-S1813-Elite` | Fingertip | 18 × 13 × 10 | **59** | `3` |
| **Elite** | **`PX6AX-GEN4-DP-S2015-Elite`** | Fingertip | **20 × 15 × 10** | **85** | `3` |
| **Elite** | `PX6AX-GEN4-IP-S1610-Elite` | Finger Pad | 16 × 10 × 7 | **55** | `2` |
| **Elite** | `PX6AX-GEN4-MC-M2020-Elite` | Palm | 20 × 20 × 5 | **9** | `1` |
| **Core** | `PX6AX-GEN4-DP-S1813-Core` | Fingertip | 18 × 13 × 10 | **86** | `3` |
| **Core** | **`PX6AX-GEN4-DP-S2716-Core`** | Fingertip | **27 × 16 × 13** | **155** | `3` |
| **Core** | `PX6AX-GEN4-DP-S3013-Core` | Fingertip + Pad | 30 × 13 × 10 | **128** | `3` |
| **Core** | `PX6AX-GEN4-IP-M2015-Core` | Finger Pad | 20 × 15 × 6 | **100** | `2` |
| **Core** | `PX6AX-GEN4-IP-M2324-Core` | Finger Pad | 23 × 24 × 6 | **135** | `2` |
| **Core** | `PX6AX-GEN4-CP-M3025-Core` | Finger Pad | 30 × 25 × 6 | **144** | `1` |
| **Omega** | **`PX6AX-GEN4-DP-M2826-Omega`** | Fingertip | **28 × 26 × 15** | **184** | `3` |
| **Omega** | **`PX6AX-GEN4-DP-L3530-Omega`** | Fingertip | **35 × 30 × 15** | **203** | `3` |
| **Omega** | `PX6AX-GEN4-CP-L5325-Omega` | Finger Pad | 53 × 25 × 6 | **246** | `1` |
| **Gripper** | `PX6AX-GEN4-GR-M2824-Gripper` | Parallel Jaw Pad | 28 × 24 × 6 | **135** | `1` |
| **Gripper** | `PX6AX-GEN4-GR-M3525-Gripper` | Parallel Jaw Pad | 35 × 25 × 6 | **150** | `1` |

---

## 3. Official GEN4 UART Command Examples (Verified Byte-Exact)

- **Read first 32 bytes of distributed force (`addr = 1038 = 0x040E`):**
  - Device ID `01`: `55 AA 09 00 01 00 FB 0E 04 00 00 20 00 CA`
  - Device ID `02`: `55 AA 09 00 02 00 FB 0E 04 00 00 20 00 C9`
  - Device ID `03` (default `DP` fingertip): `55 AA 09 00 03 00 FB 0E 04 00 00 20 00 C8`
- **Read 16-bit resultant force (`addr = 20050 = 0x4E52`, 6 bytes, `0.05 N/LSB`):**
  - `Fx` (`20050–20051`): `-200 .. +200` (`±10.0 N`)
  - `Fy` (`20052–20053`): `-200 .. +200` (`±10.0 N`)
  - `Fz` (`20054–20055`): `0 .. 500` (`0 .. 25.0 N`; footnote `*2`: if negative when pressing, invert sign — handled automatically by [`decode_gen4_resultant_6bytes`](../../paxini_grip/protocol.py))

---

## 4. Instant Bring-Up Commands for Your GEN4 Hardware

```bash
# 1. Pull latest SDK with native GEN4 support
git pull origin feat/bread-qa-resources
pip install -e ".[dev]"

# 2. Discover port and auto-probe GEN4 device ID
paxini-grip list
paxini-grip probe --port /dev/ttyUSB0     # or COM7 on Windows / /dev/cu.usbserial-* on macOS

# 3. Stream live GEN4 readings (pass your exact model name!)
paxini-grip smoke --board gen4 --port /dev/ttyUSB0 --sensor PX6AX-GEN4-DP-S2015-Elite --calibrate --auto-tare

# 4. Run live Bread QA engine on real bread!
python3 resources/scripts/paxini_bread_qa.py --mode gen4 --port /dev/ttyUSB0 --sensor PX6AX-GEN4-DP-S2015-Elite --calibrate --bread-type soft_bun --record runs/gen4_bread.csv
```
