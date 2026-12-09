# Bill of materials

Prices are rough Taobao prices in CNY (December 2026), excluding shipping. The same list is in [bom.csv](bom.csv) with Chinese search terms.

| # | Item | Qty | ≈ CNY | Notes |
|---|---|---|---|---|
| 1 | **Paxini PX6AX-GEN3-DP-S2015-Elite fingertip** (PXSR-STDDP03G, 52 taxels) | 3 | (199 ea, from Paxini) | Supplied by Paxini |
| 2 | **Paxini High-Speed Communication Board PXSR-STDOTO4B** + sensor cables + USB | 1 | from Paxini | **You need this to read the sensors.** Confirm it's in the shipment |
| 3 | NEMA17 + T8 lead screw **linear slide module**, 100 mm stroke (42步进电机 丝杆滑台模组) | 1 | 150 | Fastest build: motor, screw, rails and carriage in one unit |
| 4 | TMC2209 driver module (A4988 also works) | 1 | 18 | TMC2209 is quieter and gives smoother low-speed motion |
| 5 | ESP32 DevKit V1 (or Arduino Uno + CNC Shield V3) | 1 | 22 | |
| 6 | Driver expansion board with screw terminals | 1 | 8 | Usually has the 100 µF capacitor on board |
| 7 | 12 V 5 A enclosed PSU (or 24 V 3 A) | 1 | 35 | |
| 8 | LM2596 buck converter to 5 V (optional) | 1 | 5 | Only if the ESP32 isn't USB-powered |
| 9 | 100 µF 35 V electrolytic capacitor | 1 | 1 | |
| 10 | KW12 lever microswitch | 2 | 6 | Home switch plus a spare |
| 11 | 22 mm mushroom E-stop, NC (2-pole ideal) | 1 | 12 | |
| 12 | LED + 330 Ω | 1 | 1 | |
| 13 | 2020 aluminium extrusion, 1.5 m cut to size | 1 | 40 | |
| 14 | 2020 corner brackets, T-nuts, M5 screws | 1 set | 20 | |
| 15 | 200 × 200 × 6 mm aluminium/acrylic base plate | 1 | 30 | Put a removable food-safe board on top |
| 16 | 3D-printed probe head (`sensor_mount.scad`), PETG | 1 | 30 | Online print service if needed |
| 17 | Food-safe PE film / 0.1 mm TPU fingertip cover | 1 | 5 | |
| 18 | Wires, Dupont jumpers, JST-XH, terminals | 1 | 20 | |
| 19 | M3/M4/M5 screw assortment | 1 | 15 | |
| 20 | Powered USB hub | 1 | 45 | |
| 21 | *Optional:* 5 kg load cell + HX711 | 1 | 20 | Independent force reference for calibrating the Paxini readings |
| 22 | *Optional:* bread slicing guide (12.5 mm) | 1 | 30 | Consistent thickness |

**Total** (excluding the Paxini items): about **¥ 480–560** with the slide module. That's about USD 70–80.

**Order today, Dec 9:** items 3, 4, 5, 7, 10 and 11 are the critical path. Next-day Taobao delivery is common in Tier-1 cities. Order a spare driver and a spare ESP32 (about ¥ 40) because they're cheap insurance against a dead board on Dec 19.
