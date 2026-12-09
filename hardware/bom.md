# Bill of materials (GEN4 press)

Full shopping notes, Taobao search terms and options: **[shopping_list.md](shopping_list.md)**. Machine-readable: [bom.csv](bom.csv).

Prices are rough Taobao/京东 ranges in CNY (December 2026), excluding shipping (±30 %).

## Provided by Paxini

| # | Item | Qty | ≈ CNY | Notes |
|---|---|---|---|---|
| P1 | **PX6AX-GEN4 fingertip** (likely DP-S2015-Elite, 85 taxels) | 3 | provided | Confirm model printed on the flex |
| P2 | **GEN4 comm board** (~40 mm Al, SN e.g. Y238T01084) | 1–3 | provided | Confirm count + USB vs bare UART |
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

**Essential total (excl. Paxini): about ¥ 340–620.**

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
