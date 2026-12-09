# Shopping list — Paxini-Grip bread QA press (GEN4)

**Industrial texture-analyzer station (not a robot arm).** One motorised Z slide, three GEN4 fingertips, PC pass/fail dashboard. See `docs/why_not_a_robot_arm.md` for the SO-ARM101 cost comparison.

**Buy for Shenzhen (Taobao / 京东), Dec 9–20 2026 demo.** Prices are **rough street ranges in CNY, excl. shipping**, checked against current Taobao listings (Dec 2026). They move; treat them as ±30 % estimates. Malaysia team: same parts via Taobao Global / Lazada / Shopee, or have the Shenzhen side buy and ship.

**Recommended path = Quick kit** (pre-made Z slide). Order the ESSENTIAL block today.

## Provided by Paxini (do not buy)

| Item | Qty | Spec | Est. CNY | Class | Source |
|---|---|---|---|---|---|
| GEN4 fingertip sensor | 3 | `PX6AX-GEN4-DP-S2015-Elite` (or confirm model on the flex), ~20×15 mm dome, 85 taxels | — (list ~¥200–400 ea if bought) | PROVIDED | Paxini |
| GEN4 communication board | 1–3 | ~40 mm black Al board, SN e.g. `Y238T01084`, FPC/ZIF + white JST/USB — **confirm how many** | — | PROVIDED | Paxini |
| Sensor cable (DF53 / FPC) | 3 | Supplied with sensors (~130 mm; may need splice) | — | PROVIDED | Paxini |

> Confirm with Paxini: (1) exact fingertip model, (2) **how many** adapter boards (1 vs 3), (3) whether a High-Speed HAND board is available, (4) GEN4 manual V1.0.5 + taxel xlsx + upper-computer software.

## To buy — ESSENTIAL (quick-kit build)

| Item | Qty | Spec | Est. CNY | Class | Source / Taobao search |
|---|---|---|---|---|---|
| NEMA17 + T8 lead-screw **slide module** | 1 | 100 mm useful stroke, T8×8 preferred (8 mm/rev), 4×M4 carriage holes (20 or 30 mm grid), motor ≥1.2 A | **130–180** | ESSENTIAL | 淘宝 `42步进电机 丝杆滑台模组 行程100mm` |
| TMC2209 stepper driver module | 1 (+1 spare) | Standalone STEP/DIR, ≥1.5 A peak (MKS / BTT / FYSETC) | **15–25** ea | ESSENTIAL | `TMC2209 步进驱动模块` |
| ESP32 DevKit V1 | 1 (+1 spare) | 30-pin, CH340 or CP2102, USB-C or Micro-USB | **7–25** ea | ESSENTIAL | `ESP32 DevKit V1` |
| Driver carrier / expansion board | 1 | Screw terminals + 100 µF pad for TMC2209/A4988 | **6–12** | ESSENTIAL | `步进电机驱动扩展板` |
| 12 V 5 A enclosed PSU | 1 | Metal case, terminal cover, 60 W class | **12–40** | ESSENTIAL | `12V5A 开关电源` / 京东 same |
| KW12 lever microswitch | 2 | NO/NC, for home (+ spare) | **2–4** ea | ESSENTIAL | `微动开关 KW12` |
| 22 mm mushroom E-stop | 1 | NC (2-pole ideal: power cut + sense) | **8–18** | ESSENTIAL | `急停开关 22mm 常闭` |
| 2020 aluminium extrusion | ~1.5 m | Cut: 1×300 mm upright + 2–3×200 mm feet/brace | **30–50** | ESSENTIAL | `2020铝型材 切割` |
| 2020 brackets + T-nuts + M5 screws | 1 set | ≥4 corner brackets, 20× M5 T-nuts | **15–30** | ESSENTIAL | `2020 角码 T型螺母` |
| Base plate | 1 | 200×200×5–8 mm Al or acrylic | **20–40** | ESSENTIAL | `铝板 200x200` |
| Bread platform board | 1 | Removable food-safe cutting board ≥100×60 mm usable | **10–25** | ESSENTIAL | local supermarket / 淘宝 `砧板 小号` |
| 3D-printed probe head | 1 | From `hardware/sensor_mount.scad` (PETG) | **15–40** | ESSENTIAL | JLCPCB / 本地打印 / self |
| Wire kit | 1 | Dupont, 22 AWG silicone, JST-XH, ferrules | **15–25** | ESSENTIAL | `杜邦线 硅胶线` |
| M3/M4/M5 screw assortment | 1 | Incl. nylon-tip M3 for sensor clamps | **10–20** | ESSENTIAL | `螺丝套装 M3 M4 M5` |
| 100 µF 35 V electrolytic | 1–2 | Across driver VM–GND if carrier has none | **1** | ESSENTIAL | any electronics stall |
| Status LED + 330 Ω | 1 | Or use ESP32 onboard LED | **1** | ESSENTIAL | — |
| Powered USB hub | 1 | 4-port + external 5 V PSU | **30–60** | ESSENTIAL | `有源USB集线器` / 京东 |
| Food-safe PE film / TPU covers | 1 roll | Wrap fingertips; re-zero after fitting | **5** | ESSENTIAL | supermarket |

**Essential subtotal (excl. Paxini, excl. spares): about ¥ 340–620** (incl. food-safe caps).  
**With 1× spare ESP32 + 1× spare TMC2209: add ~¥ 30–50.**

## Optional / stretch

| Item | Qty | Spec | Est. CNY | Class | Source |
|---|---|---|---|---|---|
| 5 kg bar load cell + HX711 | 1 | Independent force reference under platform | **8–25** | OPTIONAL | `称重传感器 5kg HX711` |
| LM2596 buck 12→5 V | 1 | Only if ESP32 not USB-powered | **4–8** | OPTIONAL | `LM2596` |
| Bread slicing guide 12.5 mm | 1 | Consistent AACC thickness | **20–40** | OPTIONAL | `面包切片器` |
| Extra 2020 brace / acrylic guard | 1 | Stiffer frame / finger guard | **20–40** | OPTIONAL | — |
| Cable-chain / drag chain 10×10 | 1 | Dress fingertip cables on Z | **10–20** | OPTIONAL | `拖链 10x10` |
| DF53 extension / splice kit | 1 | If stock cables are too short (~130 mm) | **20–50** | OPTIONAL | Hirose DF53-8S or splice |
| A4988 drivers (backup) | 2 | Cheaper noisier fallback | **3–6** ea | OPTIONAL | `A4988 驱动` |
| Arduino Uno + CNC Shield V3 | 1 | Alt. to ESP32 (firmware env `uno`) | **25–40** | OPTIONAL | — |

## DIY Z-axis (only if you skip the slide module)

| Item | Qty | Spec | Est. CNY | Class | Source |
|---|---|---|---|---|---|
| NEMA17 1.5 A + T8×8 screw 150–200 mm + anti-backlash nut | 1 | Or integrated leadscrew motor | **60–130** | ALT | `42丝杆步进电机 T8` |
| MGN12H rail 200 mm + carriage | 2 | Parallel rails | **40–80**/pair | ALT | `MGN12 直线导轨 200mm` |
| Shaft couplings / end supports | 1 set | KP08 or printed | **15–30** | ALT | — |

DIY is about the same money and costs **+1 day** of alignment. Prefer the module.

## Where the money goes (quick kit)

```
Slide module .......... ¥130–180
Frame + platform ...... ¥75–145
Electronics + PSU ..... ¥50–120
USB hub ............... ¥30–60
Print + fasteners ..... ¥40–85
-------------------------------
TOTAL to buy .......... ¥320–580
Paxini sensors/boards . provided
OPTIONAL HX711 ........ +¥8–25
```

## Order-today checklist (critical path)

1. Slide module (item 1) — longest “is this the right stroke/lead?” risk.  
2. TMC2209 ×2, ESP32 ×2, 12 V 5 A PSU, E-stop, KW12 ×2.  
3. 2020 cut list + brackets (many shops cut free).  
4. Send `sensor_mount.stl` to a print shop **after measuring the real fingertip** (see assumptions).  
5. Powered USB hub.  
6. Optional: HX711 kit if you want a calibration reference on day 2.

Shenzhen next-day Taobao is normal for these SKUs. Budget **one spare day** for a dead driver/ESP32 and for reprinting the probe head.


## vs a Seeed Studio robot arm (optional stretch only)

| | This press | Seeed SO-ARM101 |
|---|---|---|
| Role | Texture analyzer (depth-controlled Z) | 6-DOF teleop / pick-and-place |
| Est. cost | **¥ 340–620** | **US $189–299** (≈ ¥ 1,400–2,200); Taobao assembled listings ~¥ 999 |
| Needed for Dec 20 demo? | **Yes** | **No** |

Links: [SO-ARM101 motor kit](https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html) · [assembled](https://www.seeedstudio.com/SO-101-Assembled-Kit-Pro-p-6691.html) · write-up: `docs/why_not_a_robot_arm.md`.
