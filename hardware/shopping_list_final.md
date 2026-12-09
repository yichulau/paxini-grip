# Final shopping list (merged, lowest cost): decided 9 Dec 2026

This list is based on the simulation study in `experiments/design_comparison/` and on `docs/final_design.md`.
**Every price is a Taobao listing estimate (±30 %, excluding shipping)**, not a quote.
Paxini provides the 3 GEN4 boards and 6 fingertips (not listed).

Claude's simplicity is kept where the data showed no penalty: the slide module, the VHB-on-aluminium-strip mount and hand-cut slices.
These changes are backed by the data:
- ESP32 + TMC2209 replaces the ZK-SMC02. It is cheaper or the same price, and it streams position.
- An AACC 25 % press with thickness measurement replaces the fixed stroke.

## Phase 1: press + handheld (order Thu 10 Dec)
| Group | Item | Qty | Spec | Taobao search | Est. ¥ | From |
|---|---|---|---|---|---|---|
| Press | NEMA17 + T8 lead-screw slide module, 100 mm stroke | 1 | T8×8 preferred, motor ≥1.2 A, 4×M4 carriage | `42步进电机 丝杆滑台模组 行程100mm` | 130–180 | Claude + ours |
| Press | ESP32 DevKit V1 (30-pin) | 1 | CH340/CP2102, USB | `ESP32 DevKit V1` | 7–25 | ours (replaces ZK-SMC02) |
| Press | TMC2209 stepper driver module | 1 | standalone STEP/DIR | `TMC2209 步进驱动模块` | 15–25 | ours |
| Press | Driver expansion board | 1 | screw terminals + 100 µF | `步进电机驱动扩展板` | 6–12 | ours |
| Press | 12 V 5 A enclosed PSU | 1 | 60 W, terminal cover | `12V5A 开关电源` | 12–40 | both |
| Press | 22 mm mushroom E-stop, NC | 1 | cuts 12 V to the driver | `急停开关 22mm 常闭` | 8–18 | ours |
| Press | KW12 lever microswitch | 2 | home switch + spare (optional, ZERO works without) | `微动开关 KW12` | 4–8 | ours |
| Frame | 2020 aluminium extrusion | ~1 m | 1× 300 mm post + 2× 200 mm feet | `2020铝型材 切割` | 25–45 | ours |
| Frame | 2020 corner brackets + T-nuts + M5 | 1 set | 4 brackets, 12 T-nuts | `2020 角码 T型螺母` | 12–25 | ours |
| Frame | Base plate 200×200×6 mm | 1 | Al or acrylic | `铝板 200x200x6` | 20–40 | ours |
| Mount | Aluminium flat bar 3×20 mm | 0.5 m | cut 100 mm, drill 2×M4 | `铝排 3x20 铝条` | 5–10 | Claude |
| Mount | 3M VHB tape 4910/4991 | 1 roll | 19–25 mm wide | `3M VHB 4910 双面胶` | 10–25 | Claude (data: no penalty) |
| Hygiene | Food-safe flat silicone caps ~15 mm | 6 | for all 6 tips | `食品级硅胶垫 圆形 15mm` | 10–30 | ours |
| Hygiene | Food-safe cutting board (platform) | 1 | ≥100×60 mm usable | `砧板 小号` | 10–25 | both |
| Wiring | Wire kit: Dupont + 22 AWG silicone + JST-XH | 1 |  | `杜邦线 硅胶线` | 15–25 | both |
| Wiring | M3/M4/M5 screw assortment | 1 |  | `螺丝套装 M3 M4 M5` | 10–20 | both |
| Wiring | 100 µF 35 V capacitor + LED + 330 Ω | 1 |  | `电解电容 100uF` | 2–2 | ours |
| PC | 4-port powered USB hub | 1 | external 5 V adapter | `有源USB集线器 4口` | 30–60 | ours |
| Handheld | Handheld probe shell print (PETG) | 1 | handheld_probe.scad, 2 halves | `3D打印代打印 PETG` | 20–50 | ours (board 3) |
| Handheld | M3 heat-set inserts + M3×10 screws | 1 set |  | `M3热熔铜螺母 滚花` | 8–15 | ours |
| Handheld | Braided USB cable 2 m | 1 | match board 3 socket | `编织 USB 数据线 2米` | 10–20 | ours |

**Phase 1 total: ≈ ¥ 369–700** (estimate).

## Phase 2 / optional (by Dec 20, only once phase 1 works)
| Group | Item | Qty | Spec | Taobao search | Est. ¥ | From |
|---|---|---|---|---|---|---|
| Camera | 1080p UVC USB camera, fixed focus | 1 | manual exposure + WB | `USB摄像头 1080P 免驱 UVC 定焦` | 60–150 | phase 2 |
| Camera | USB LED ring light 10 in | 1 | dimmable, 5600 K | `环形补光灯 USB 10寸 可调光` | 25–60 | phase 2 |
| Camera | 1/4" mini ball head + 2020 arm | 1 |  | `1/4 球形云台 迷你` | 20–40 | phase 2 |
| Camera | 18 % grey card + steel ruler | 1 | colour + mm/px calibration | `18%灰卡 + 钢尺` | 10–20 | phase 2 |
| Gripper | Servo parallel-jaw gripper kit | 1 | ≥55 mm opening | `舵机夹爪 平行夹爪 机械爪 铝合金` | 35–80 | phase 2 (board 2) |
| Gripper | MG996R servo | 1 | skip if kit includes | `MG996R舵机 金属齿 180度` | 15–30 | phase 2 |
| Gripper | XL4016 buck 12→6 V 5 A | 1 | servo supply | `XL4016 降压模块 5A` | 8–15 | phase 2 |
| Gripper | Gripper finger prints (PETG) | 2 | gripper_finger.scad | `3D打印代打印 PETG` | 10–20 | phase 2 |
| Option | Bread slicing guide 12.5 mm | 1 | only for the ZK-SMC02 fallback | `面包切片器` | 20–40 | optional |
| Option | 5 kg load cell + HX711 | 1 | force cross-check | `称重传感器 5kg HX711` | 8–25 | optional |
| Option | 4-tip strip: nothing to buy | — | board 2 on the same strip | — | 0 | optional |
| Option | Base plate 300×220 (if gripper) | 1 | replaces 200×200 (net) | `铝板 300x220x6` | 10–20 | phase 2 |

**Phase 2 / optional total: ≈ ¥ 221–500** (estimate).
**Everything together: ≈ ¥ 590–1200.**

## Dropped compared with the earlier lists
- **3D-printed press head:** the VHB-on-aluminium-strip mount showed no penalty (saves ¥15–40 and a print).
- **7-port hub:** a 4-port hub is enough for phase 1 (board 1, board 3, ESP32).
- **ZK-SMC02 + TB6600-class driver** (≈ ¥45–75 estimate): if they've already been bought, they work as a fallback with surface-referenced analysis plus a slicing guide. The simulation gives 97.1 % accuracy and 4.6 % CV for that setup.
