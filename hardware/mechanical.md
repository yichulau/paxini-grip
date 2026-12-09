# Mechanical design: industrial texture-analyzer station (GEN4)

Compact, low-cost, **aluminium-extrusion** station — **not a robot arm**. One motorised vertical slide carries three Paxini GEN4 fingertips. PC dashboard does firmness, stickiness pull-off, 3-finger grip/squeeze, and pass/fail. Arm comparison: [docs/why_not_a_robot_arm.md](../docs/why_not_a_robot_arm.md).

![Assembly overview](img/assembly_overview.png)

```
            ┌──────── home switch (top of travel, pos = 0 mm)
            │
   ┌────────┴────────┐  2020 upright (300 mm)
   │  NEMA17 motor   │
   │  ║ T8 screw ║   │  100 mm stroke slide module, carriage moves DOWN (+mm)
   │  ║ carriage ║───┼──► probe head (sensor_mount.scad)
   │  ║          ║   │      [tip0]  [tip1]  [tip2]   ← 3× GEN4 DP-S2015, pads down, 28 mm pitch
   │                 │            ▼        ▼        ▼
   │                 │      ┌───────────────────────┐
   │                 │      │   bread slice(s)      │  25 mm (2 × 12.5 mm, AACC 74-09)
   └─────────────────┘   ═══╧═══════════════════════╧═══ bread platform (+ optional HX711)
  ════════════════════════════════════════════════════  base plate + 2020 feet
```

**Envelope:** ≈ 220 × 220 × 320 mm. **Demo target:** buildable in ~5–7 days with the quick-kit slide module.

Also see: [exploded parts](img/exploded_parts.png) · [Z-axis detail](img/z_axis_detail.png) · [shopping list](shopping_list.md).

## Frame
* Base: 200 × 200 mm plate on two 200 mm 2020 extrusions (feet).
* Upright: one 300 mm 2020 extrusion, squared to the base with two corner brackets. Add a 45° brace (a 2020 offcut) if the rig flexes. Loads are under ~30 N, but **frame compliance reads as fake depth**, so stiffer is better.
* The slide module bolts to the upright. Its carriage faces the platform.
* Keep the electronics (ESP32, driver, PSU, E-stop) on a side/rear panel — not on the moving carriage.

## Z-axis (quick kit)
* **Buy:** one NEMA17 + T8 lead-screw linear slide module, **100 mm** useful stroke.
* Prefer **T8×8** (8 mm/rev) → firmware default **400 steps/mm** at 1/16 microstepping (200 × 16 / 8).
* If the module is **T8×4** (4 mm/rev), run `SET steps_per_mm 800`.
* Soft limit `max_travel` = 80 mm (leave margin above the platform).
* Home at the **top**; `+mm` = probe moves **down** into the bread.
* Anti-backlash nut if the module offers it — TPA and poke reverse direction.
* Details: [z_axis_detail.png](img/z_axis_detail.png). Firmware defaults: `firmware/include/config.h`.

### DIY alternative (skip unless you enjoy alignment)
NEMA17 + T8 screw + 2× MGN12H 200 mm rails + printed/coupler supports. Same money, +1 day.

## Probe head (`sensor_mount.scad` → `sensor_mount.stl`)
![Probe head 3-view](img/sensor_mount_views.png)

* A bar with three sockets, one per fingertip, at **28 mm pitch** (editable). Pads point straight down; cables exit through the front slots.
* A vertical plate with a 4 × M4 pattern (**20 mm** grid default, set `mount_grid = 30` for some slides) bolts to the carriage — **measure the carriage hole pattern**.
* **ASSUMPTION:** socket **15.4 × 20.4 × 9 mm** matches the DP-S2015 body (GEN3 and GEN4 share the S2015 envelope). **Measure the real GEN4 fingertip** (`tip_w`, `tip_l`, `tip_depth`) before printing. GEN4 domes are a bit taller (`pad_proud ≈ 5 mm`).
* Clamp each fingertip with a nylon-tipped M3 or foam tape. Do not crush the body — stress shows up as a force offset. Re-zero after mounting.
* Coplanar pads within **±0.2 mm**. Shim or level against a flat plate.
* Optional OpenSCAD flag `board_pocket` can hold one ~40 mm adapter board on the head; usually better to leave boards on the frame and only run the FPC to the head.

## Food-safe contact caps (required for stickiness)
* Slip a **flat food-grade silicone/TPU cap** (~15 mm) over each dome, or wrap PE film tightly over a printed flat washer.
* Re-zero after fitting. Caps increase contact area (update `FINGERTIP_AREA_M2`) and let dough wet the face for pull-off.
* Bare GEN4 domes are fine for firmness/TPA maps; they often **fail stickiness** (no tensile peak).

## Bread platform
* Flat, rigid, removable food-safe board; 3 mm lip on two sides so the slice cannot slide.
* Test area ≥ **100 × 60 mm** so all three pads land on crumb, not crust edge.
* Crust test: loaf crust-up on a V-cradle (two 2020 offcuts).
* **Optional HX711 + 5 kg load cell under the platform:** worth it for day-2 sanity checks. GEN4 resultant LSB is **0.05 N** (confirmed on SPI); taxel LSB assumed 0.1 N. A cheap cell lets you press a known mass (100 g ≈ 0.98 N) and compare. Not required for the demo if time is short.

## Electronics placement & PC link
* ESP32 USB + Paxini board USB(s) → **powered USB hub** → PC.
* **Option A (matches the photo):** one USB/serial adapter board per fingertip (ZIF ← sensor, white connector → USB). Host:  
  `paxini-grip … --sensor-gen 4 --sensor-board serial --sensor-port P1,P2,P3`
* **Option B:** one High-Speed HAND board with three module slots (ask Paxini). Host:  
  `paxini-grip … --sensor-gen 4 --sensor-board high-speed --sensor-port P`  
  GEN4 HAND firmware is **unverified** — run `paxini-grip sniff` first (see `docs/gen4_notes.md`).
* Wiring diagram: [img/wiring_gen4.png](img/wiring_gen4.png). Pin map: [pinmap.md](pinmap.md). Power: [img/power_budget.png](img/power_budget.png).

## Calibration checks (day 1)
1. **Steps/mm:** `MOVE 50 5`, measure with calipers, `SET steps_per_mm`.
2. **Backlash:** mark carriage, jog +/− 5 mm, measure lost motion.
3. **Force sanity:** known mass or HX711 vs Paxini Fz (GEN4 resultant 0.05 N/LSB; pressing should be **positive** after our sign flip).
4. **Sensitivity:** expect ~**0.5–3 N** on bread at 25 % strain with fingertips (much smaller than the 36 mm AACC probe).

## Safety & food
* Lead screw can pinch — E-stop cuts motor V+, soft limit above the platform, current ≤ need (~0.8 A RMS).
* Mains stays inside the PSU enclosure. Food: PE film on pads, removable board, gloves; bread that touched the rig is not food.


## Supported QA tests on this station
| Test | Motion | Sensor note |
|---|---|---|
| Firmness (AACC 25% of 25 mm) | PRESS @ 1.7 mm/s | Resultant Fz |
| Stickiness pull-off | STICK (0.5 mm/s, 4 mm retract) | **GEN4 resultant tensile (neg Fz)**; taxels cannot |
| 3-fingertip grip/squeeze | PRESS hold 1 s | Fz + Fx/Fy shear + P=F/A |
| TPA / relaxation / crust / poke | existing | unchanged |
| Pass/fail | dashboard | `config.PASS_FAIL` bands |

### Paxini tensile / pull force — design flag
GEN4 **resultant** is signed → pull-off is measurable as negative Fz after our sign convention. Taxel Fz is uint8 → compression only. The mock bread model is compression-only, so `run stickiness --mock` always reports "no tension"; confirm on hardware with a capped fingertip on a sticky dough or silicone pad.


## Six-tip + vision update (3 boards × 2 tips)
- **Press head:** `sensor_mount.scad` now holds 2 tips at 30 mm pitch, with board 1 in a pocket on the carriage plate.
- **Gripper:** an aluminium parallel-jaw kit with an MG996R servo sits on the platform, right of the press axis. `gripper_finger.scad` puts one tip on each jaw, facing inward. The servo runs off its own 6 V buck. ASSUMPTIONS: jaw opening is 60 mm at 20°, closed at 160°, and jaw holes are 2 × M3 at 12 mm. Measure the kit.
- **Handheld:** `handheld_probe.scad` is a two-part PETG shell (≈ 120 × 50 × 22 mm), with 2 tips at 22 mm pitch at the nose, the board inside and USB out the tail.
- **Camera:** a second 2020 upright at the rear right carries a 250 mm arm. The camera sits about 250 mm above the platform with the LED ring around the lens, and photos are taken with the press head parked at home. ASSUMPTION: mm/px is about 0.12 at 1080p; calibrate with a ruler in the frame.
- **Footprint:** about 300 × 220 × 370 mm, on a 300 × 220 base plate.
- Figures: `img/assembly_overview.png`, `img/exploded_parts.png`, `img/wiring_six_tip.png`, `img/test_modes.png`, `img/printed_parts_views.png`.
