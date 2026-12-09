# Mechanical design: a single-axis tactile press

```
            ┌──────── home switch (top of travel, pos = 0 mm)
            │
   ┌────────┴────────┐  2020 upright (300 mm)
   │  NEMA17 motor   │
   │  ║ T8 screw ║   │  100 mm stroke slide module, carriage moves DOWN (+mm)
   │  ║ carriage ║───┼──► probe head (sensor_mount.scad)
   │  ║          ║   │      [tip0]  [tip1]  [tip2]   ← 3 fingertips, pads facing down, 28 mm pitch
   │                 │            ▼        ▼        ▼
   │                 │      ┌───────────────────────┐
   │                 │      │   bread slice(s)      │  25 mm (2 × 12.5 mm, AACC 74-09)
   └─────────────────┘   ═══╧═══════════════════════╧═══ bread platform (removable board)
  ════════════════════════════════════════════════════  base plate + 2020 feet
```

## Frame
* Base: 200 × 200 mm plate on two 200 mm 2020 extrusions (feet).
* Upright: one 300 mm 2020 extrusion, squared to the base with two corner brackets. Add a 45° brace (a 2020 offcut) if the rig flexes. Loads are under 30 N, but **frame compliance reads as fake depth**, so stiffer is better.
* The slide module bolts to the upright. Its carriage faces the platform.

## Probe head (`sensor_mount.scad` → `sensor_mount.stl`)
* A bar with three sockets, one per fingertip, at 28 mm pitch (adjustable). The pads point straight down, and the cables exit through the front slots.
* A vertical plate with a 4 × M4 pattern (20 mm grid, adjustable to 30) bolts to the slide carriage.
* **ASSUMPTION:** the socket size of 15.4 × 20.4 × 9 mm is a guess for the DP-S2015 body. **Measure the real sensor** and edit `tip_w`, `tip_l` and `tip_depth` before printing.
* Clamp each fingertip with a nylon-tipped M3 screw or a strip of foam tape. Don't overtighten, because body stress can show up as a force offset. Re-zero (calibrate) after mounting.
* All three pads must sit in one plane within ±0.2 mm. Shim them, or level them against a flat plate before tightening.

## Bread platform
* Use a flat, rigid, removable food-safe board, with a 3 mm lip on two sides so the slice can't slide.
* The test area must be at least 100 × 60 mm so all three fingertips land on crumb, not on the crust edge.
* For the crust test, lay the loaf crust-up on a V-cradle (two 2020 offcuts work).

## Calibration checks (day 1)
1. **Steps/mm:** command `MOVE 50 5` and measure the carriage travel with calipers. Adjust with `SET steps_per_mm`.
2. **Backlash:** use an anti-backlash nut. TPA and the poke test both reverse direction.
3. **Force sanity:** press a fingertip onto the optional load cell or a kitchen scale and compare it with Paxini Fz (0.1 N per count). Fz is a **uint8** of 0.1 N, so it **saturates at 25.5 N**.
4. **Sensitivity:** a fingertip is much smaller than the 36 mm AACC probe. Expect only about **0.5–3 N** on bread at 25 % strain. If fresh bread reads only 0–2 counts, see the mitigations in [docs/test_protocols.md](../docs/test_protocols.md#sensitivity-risk).

## Safety
* Motor force is limited, but a lead screw can still pinch. Keep fingers out of the travel area, set the driver current no higher than needed, and keep the soft limit (`max_travel`) above the platform.
* The E-stop cuts motor V+ and latches the firmware into `ESTOP`. You must release it and send `HOME` before any motion.
* Mains wiring stays inside the PSU's enclosure, with the terminal cover fitted. Use a fused, grounded IEC inlet.
* Food hygiene: use film over the fingertips, a removable board, and gloves. Don't let bread that touched the rig go back into the food chain.
