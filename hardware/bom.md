# Bill of materials (GEN4 press)

Full shopping notes, Taobao search terms and options: **[shopping_list.md](shopping_list.md)**. Machine-readable: [bom.csv](bom.csv).

Prices are rough Taobao/京东 ranges in CNY (December 2026), excluding shipping (±30 %).

## Provided by Paxini

| # | Item | Qty | ≈ CNY | Notes |
|---|---|---|---|---|
| P1 | **PX6AX-GEN4 fingertip** (likely DP-S2015-Elite, 85 taxels) | 6 | provided | Confirm model printed on the flex |
| P2 | **GEN4 comm board** (~40 mm Al, SN e.g. Y238T01084) | 3 | provided | 2 tips each; confirm USB vs bare UART |
| P3 | Sensor cables | 3 | provided | May need lengthening |

## To buy (quick-kit essential)

| # | Item | Qty | ≈ CNY | Notes |
|---|---|---|---|---|
| 1 | NEMA17 + T8 **slide module**, 100 mm stroke | 1 | 130–180 | Preferred; motor+screw+rails+carriage |
| 2 | TMC2209 driver (+ spare) | 1–2 | 15–25 ea | Quiet; A4988 works |
| 3 | ESP32 DevKit V1 (+ spare) | 1–2 | 7–25 ea | Or Uno + CNC Shield |
| 4 | Driver expansion board | 1 | 6–12 | Screw terminals |
| 5 | 12 V 5 A enclosed PSU | 1 | 12–40 | |
| 6 | KW12 microswitch | 2 | 2–4 ea | Home + spare |
| 7 | 22 mm E-stop NC | 1 | 8–18 | |
| 8 | 2020 extrusion ~1.5 m cut | 1 | 30–50 | |
| 9 | 2020 brackets / T-nuts / M5 | 1 set | 15–30 | |
| 10 | 200×200 base plate | 1 | 20–40 | |
| 11 | Food-safe bread board | 1 | 10–25 | Removable |
| 12 | Probe head print (`sensor_mount.scad`) | 1 | 15–40 | PETG; measure sensors first |
| 13 | Wire / connector kit | 1 | 15–25 | |
| 14 | M3/M4/M5 assortment | 1 | 10–20 | Nylon-tip M3 for clamps |
| 15 | 100 µF 35 V + LED 330 Ω | 1 | 1–2 | |
| 16 | Powered USB hub | 1 | 30–60 | |
| 17 | PE film / TPU covers | 1 | 5 | Re-zero after fitting |
| 17b | Food-safe flat silicone/TPU caps | 3 | 10–30 | Required for stickiness wet-out |

**Essential total (excl. Paxini): about ¥ 340–620 for the press alone; ≈ ¥ 616–1,250 with the six-tip + vision delta below.**

## Optional

| # | Item | Qty | ≈ CNY | Notes |
|---|---|---|---|---|
| 18 | 5 kg load cell + HX711 | 1 | 8–25 | Force reference under platform |
| 19 | LM2596 12→5 V | 1 | 4–8 | If ESP32 not on USB |
| 20 | Bread slicing guide 12.5 mm | 1 | 20–40 | |
| 21 | Drag chain / DF53 splice | 1 | 10–50 | Cable dress / length |

## Visuals

| File | What |
|---|---|
| [img/assembly_overview.png](img/assembly_overview.png) | Front elevation of the whole rig |
| [img/exploded_parts.png](img/exploded_parts.png) | Labelled parts / buy map |
| [img/z_axis_detail.png](img/z_axis_detail.png) | Slide module + steps/mm |
| [img/wiring_gen4.png](img/wiring_gen4.png) | GEN4 wiring (Option A serial boards / Option B HAND) |
| [img/power_budget.png](img/power_budget.png) | 12 V / USB power budget |
| [img/sensor_mount_views.png](img/sensor_mount_views.png) | Probe-head STL 3-view |
| [sensor_mount.scad](sensor_mount.scad) / [.stl](sensor_mount.stl) | Printable probe head |


## Six-tip + vision delta (Dec 2026: 3 boards × 2 tips, camera, gripper, handheld)

Paxini supplied **3 GEN4 comm boards + 6 fingertips** (2 per board). Board 1 = press head,
board 2 = servo pinch gripper, board 3 = handheld baker probe. New parts to buy:

| Item | Qty | Spec | Taobao search | Est. ¥ | Class | Notes |
|---|---|---|---|---|---|---|
| USB camera 1080p UVC | 1 | 1080p UVC webcam/module, fixed focus, driver-free | USB摄像头 1080P 免驱 UVC 定焦 | 60–150 | essential | Manual exposure + manual white balance supported (check listing). 60–90° FOV |
| LED ring light | 1 | 10–12 in USB LED ring, dimmable, 5600 K | 环形补光灯 USB 10寸 可调光 | 25–60 | essential | Fix brightness + colour temp; no room light on the sample |
| 1/4" ball head | 1 | Mini ball-head mount 1/4-20 | 1/4 球形云台 迷你 | 10–25 | essential | Camera to 2020 arm |
| 2020 camera upright + arm | 1 | 2020 extrusion 330 mm + 250 mm cut, 2 corner brackets | 2020铝型材 定制切割 角码 | 20–35 | essential | Rear-right upright, arm over platform |
| Grey card + steel ruler | 1 | 18% grey card + 150 mm ruler | 18%灰卡 白平衡卡 + 钢尺 | 10–20 | essential | Colour + mm/px calibration |
| Servo parallel-jaw gripper kit | 1 | Aluminium parallel gripper for MG996R (servo often not incl.) | 舵机夹爪 平行夹爪 机械爪 铝合金 | 35–80 | essential | ≥ 55 mm opening; measure jaw holes |
| MG996R servo | 1 | Metal-gear 180° servo, 10+ kg·cm | MG996R舵机 金属齿 180度 | 15–30 | essential | Skip if the kit includes one |
| 6 V 5 A buck | 1 | XL4016 / 300 W buck module, 12→6 V | XL4016 降压模块 5A | 8–15 | essential | Servo stall ≈ 2.5 A; never power servo from ESP32 |
| Gripper finger adapter print | 2 | PETG print gripper_finger.scad | 3D打印代打印 PETG | 10–20 | essential | Mirror one |
| Handheld probe shell print | 1 | PETG print handheld_probe.scad, 2 halves | 3D打印代打印 PETG | 20–50 | essential | Board 3 inside |
| M3 heat-set inserts + screws | 1 | M3×5 inserts ×20 + M3×10 screws | M3热熔铜螺母 滚花 | 8–15 | essential | Probe shell + gripper |
| Braided USB cable 2 m | 1 | USB A/C 2 m (match board 3 socket) | 编织 USB 数据线 2米 | 10–20 | essential | Handheld to laptop |
| 7-port powered USB hub | 1 | 7-port USB 3.0, own 5 V 3–4 A adapter (replaces the 4-port) | 7口USB HUB 带电源 独立供电 | 50–110 | essential | Net +¥20–50 vs the 4-port; 3 boards + ESP32 + camera + light |
| Bigger base plate | 1 | 300×220×6 mm Al or acrylic (replaces 200×200) | 铝板 300x220x6 定制 | 30–60 | essential | Net +¥10–20; fits the gripper + camera upright |
| Food-safe caps (3 more) | 3 | Silicone/TPU flat caps ~15 mm | 食品级硅胶垫 圆形 | 10–30 | essential | 6 total: press, jaws, probe |
| Servo extension + Dupont | 1 | 30 cm servo lead + JST | 舵机延长线 30cm | 5–10 | essential |  |
| EVA carry case | 1 | Small hard case for the handheld probe | EVA 工具收纳盒 小号 | 20–40 | optional | Field trips VN / ID |

**Delta (essential, net of the hub/base-plate swaps): ≈ ¥ 276–630.**
**New essential total (excl. Paxini): ≈ ¥ 616–1250** (was ¥ 340–620). Optional carry case +¥ 20–40.
Prices are Taobao listing estimates (Dec 2026), ±30 %, excluding shipping.
