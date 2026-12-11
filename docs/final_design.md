# Final design: Paxini-Grip bread QA rig (updated 11 Dec 2026)

*Updated 11 Dec 2026 after real GEN4 hardware bring-up (`ADAPTER_FW02.40`, 2×85-taxel fingertips verified streaming at ~91 Hz), Arduino Uno + CNC Shield V3 selection, and crusty artisan bread / baguette target samples. Simulation numbers from `experiments/design_comparison/` remain labelled as predictions until hardware validation on Dec 12–15.*

![headline](../experiments/design_comparison/results/headline_metrics.png)

## Why bread manufacturers pay for this (Value Proposition)
A commercial bakery or artisan chain (e.g. par-baked baguettes, bánh mì, hotel/airline rolls, industrial bun lines) does **not** buy a sensor just to confirm 3-day-old bread is hard. They lose money every day in four places where **cameras and \$5 single-axis load cells fail**:

| Capability | Camera | \$5 Load Cell / TA.XT | **Paxini GEN4 (2 × 85-taxel 3-axis)** |
|---|---|---|---|
| Surface colour / shape | Yes | No | Pair with optional camera |
| Bulk firmness (1D `Fz`) | No | Yes | **Yes** |
| **Crust crispness vs. leathery/soggy crust** *(huge on baguettes & bánh mì)* | Blind (looks identical!) | Weak | **Yes — 91 Hz micro-fracture drops + 3-axis shear (`Fx, Fy`)** |
| **Hidden internal defects (hollow pockets, dense/gummy core)** | Blind | Blind (averages into 1 number) | **Yes — 170-taxel spatial uniformity + left-vs-right tip delta** |
| **Non-destructive QA on whole loaves/rolls** | Yes | Usually destructive (sliced) | **Yes — gentle 4–8 mm press or 2-finger pinch (0% waste)** |
| **Cost & line-side deployment** | Low | \$15k–\$40k lab instrument | **<\$1k benchtop Rig + calibrated line-side Glove** |

**Actionable bakery root-cause mapping (shown live inside Rerun):**
- **PASS — Optimal Fresh:** crisp micro-fracture on crust (baguette) + elastic springback + uniform taxel pressure.
- **REJECT — Stale / Leathery (Shelf-life risk):** elevated firmness, smooth rubbery crust curve (no crackle drops), reduced springback → flags early staling before retail returns (5–15% of bakery revenue).
- **ALERT — Underbaked / Gummy Core (Check oven belt/temp):** low firmness with **low elastic recovery** (crumb stays dented; high loading/unloading hysteresis and higher shear).
- **WARN — Hollow / Uneven Crumb (Check proofer/mixer):** high spatial variance across the 85 taxels or large left-vs-right fingertip mismatch on visually identical loaves.

**Unified Rig + Glove Story:**
- **The Rig** (Board 1) = calibrated benchtop QC golden standard (<\$1k replacement for a \$25k lab texture analyzer, plus 3D spatial taxel imaging).
- **The Glove** (Board 2) = line-side / oven-side audit tool calibrated against the Rig, standardizing a veteran head baker's squeeze across shifts and factories.

## Decision in one paragraph
- **Build:** an upright 100 mm T8 lead-screw slide module bolted to a rigid cutting-board base, carrying a **short stiff aluminium press head (70–90 mm overhang, or L-angle)** with **two GEN4 85-taxel tips on thin VHB/double-sided tape** at 30 mm pitch, plus a **simple V-cradle (two parallel rails ~45 mm apart)** on the base so curved crusty rolls/baguettes do not roll or tilt.
- **Controller (actual bought hardware):** **Arduino Uno R3 + CNC Shield V3 (X-axis slot) + A4988 driver (1/8 microstepping = 200 steps/mm) + 12 V 6 A PSU**, flashed with `pio run -e uno -t upload`. Paxini Board 1 connects directly to the laptop over USB (never wired to the Arduino).
- **Two test modes on the same rig (tailored for crusty artisan bread / baguettes):**
  1. **Whole-roll / Crust-up press (Non-destructive):** touch-off on the curved top crust, press **5–8 mm at 1.7 mm/s**, hold 2 s, return → captures **crust crackle (91 Hz force-drop count + shear `Fx/Fy`)**, crust stiffness, and whole-loaf springback.
  2. **Cut-face Crumb press (AACC 74-09 style):** touch-off on cut crumb face, press **25 % thickness (6.25 mm on 25 mm)** at 1.7 mm/s, return → captures **crumb firmness, hysteresis/gumminess, and 85-taxel honeycomb uniformity**.
- **Readout:** surface-referenced force, elastic recovery %, crust crackle index, and 170-taxel spatial uniformity across 2 presses per sample.
- **Predicted results** (simulation, flat-slice firmness):

| | Our final design | Claude's rig |
|---|---|---|
| Fresh/1-day/2-day accuracy | 97.9 % | 82.4 % |
| Test-retest CV | 4.2 % | 24.6 % |
| False pass/fail | 3.9 % | 17.9 % |

## Decisions and the evidence for each
| Decision | Chosen | Evidence / rationale | Claude's version kept? |
|---|---|---|---|
| **Firmness depth reference** | Force at target strain measured from the fitted surface, not peak force at the end of a fixed stroke | Single biggest factor: fixed stroke turns height/shape error (especially on curved baguettes!) into depth error (CV 24.6 % vs 4.2–8 %) | No |
| **Motion controller** | **Arduino Uno R3 + CNC Shield V3 + A4988** (1/8 microstepping, `pio run -e uno`) | Bought in Huaqiangbei; `firmware/` already supports `[env:uno]` with `STEP=D2, DIR=D5, EN=D8`, streaming `pos_mm` and running `ZERO`/`MOVE`/`AACC`/`TPA`. Extra Y/Z slots on the CNC Shield even leave room for future lateral shear-rub or conveyor indexing | Updated to bought Uno + CNC Shield |
| **Mechanics for crusty rolls** | Short stiff arm (70–90 mm overhang or L-angle) + simple **V-cradle** on base | Prevents cantilever flex on stiff crusts and stops curved baguettes/rolls from rolling during a vertical press | Upgraded for crusty bread |
| **Bread QA protocol** | **4 factory classes** (Fresh optimal / Stale-leathery / Underbaked-gummy / Hidden internal defect) across **Whole-crust** + **Cut-crumb** | Proves value beyond a \$5 load cell: crust crackle + 85-taxel spatial defect detection + non-destructive whole-loaf QA | Upgraded |
| **Mount** | Thin strong double-sided tape / 3M VHB under aluminium bar (no thick foam tape) | VHB vs rigid: ≤ 1 pp and ≤ 0.1 pp CV | **Yes** |
| **Contact detection** | Fit `F^(1/1.2)` against position and extrapolate to 0 N (0.1 N threshold fallback) | Removes ~0.86 mm threshold lag and auto-handles uneven baguette heights without a slicing guide | Partly |
| **Tips / presses** | 2 GEN4 tips (85 taxels each = 170 taxels total) × 2 presses | Left-vs-right tip delta + 85-taxel variance catch hollow crumb pockets and uneven baking | 2 tips: yes |
| **Home switch** | Optional (`ZERO` + `calibrate-platform` workflow works without one) | Thickness/height needs a platform reference, not a top switch | — |

## Board / tip allocation (3 boards × 2 tips)
| Board | Phase 1 (Thu 10 – Sat 12 Dec) | Phase 2 (by Sun 20 Dec demo) | Why |
|---|---|---|---|
| **1** | **Press rig head**, 2 GEN4 tips at 30 mm pitch (**verified 11 Dec at ~91 Hz**, `ADAPTER_FW02.40`) | Same (Benchtop QC Standard) | Core calibrated instrument |
| **2** | **Wearable glove** (thumb + index GEN4 tips, Velcro strap on back of hand) | Line-side audit demo calibrated to Board 1 | Non-destructive whole-baguette pinch ("digitised baker's squeeze") |
| **3** | Spare board + 2 spare tips | Instant hot-swap backup for demo day | Zero single-point hardware risk |

## Camera
Optional Phase 2 add-on (Dec 14–18): a UVC webcam + ring light to show **"What the camera sees (identical golden crust) vs. What Paxini feels (crackle, springiness, hidden hollow cavity)"**.

## Build steps (current Uno + CNC Shield hardware)
1. **Frame & V-cradle:**
   - Mount the 100 mm T8 lead-screw slide vertically on the rigid chopping board using 4 × 40 mm L-brackets (no wobble).
   - Tape/screw two parallel rails (~45 mm apart) directly under the press head to form a **V-cradle** for curved baguettes/rolls (removable/flat beside it for flat crumb slices).
2. **Mount the tips:**
   - Bolt a stiff aluminium strip (**70–90 mm** overhang, 3 × 20 mm or L-angle) to the carriage.
   - Clean with IPA and stick the 2 GEN4 tips pad-down at 30 mm pitch using thin strong double-sided tape / VHB (no foam tape).
   - Mount Paxini Board 1 on top of the carriage/strip with gentle FPC slack; connect Board 1 to the laptop with a **verified data USB cable** (avoid 5A e-marked charging-only cables; on macOS it enumerates as `/dev/cu.usbmodem*`).
3. **Electronics (Arduino Uno + CNC Shield V3):**
   - Plug CNC Shield V3 onto Arduino Uno R3.
   - Fit **MS1 + MS2 jumpers only** under X-axis (**1/8 microstepping = 200 steps/mm**).
   - Insert A4988 in X-axis slot (match `EN` pin, attach heatsink, verify `Vref ≈ 0.8 V`).
   - Wire NEMA17 4 wires to X motor header; wire **12 V 6 A PSU** via DC female jack to shield power terminals (**check polarity: Red +, Black −** before powering on).
   - Connect Uno to laptop via blue USB A-B cable (separate from Paxini).
4. **Firmware:**
   - Flash with `pio run -e uno -t upload` (in `firmware/`).
   - Open monitor (`pio device monitor -b 115200`), verify `microsteps=8` and `steps_per_mm=200`.
   - Jog tips clear of base → `ZERO` → test `MOVE 5 2` (down 5 mm; `SET invert_dir 1` if inverted) → verify `MOVE 20 2` = 20 mm with a ruler → test `AACC` in air.
5. **Sensor check (VERIFIED 11 Dec):**
   - `paxini list` → confirm `/dev/cu.usbmodem*` (`Paxini__Adapter`, `28E9:018A`).
   - `paxini-smoke --port /dev/cu.usbmodem* --calibrate --duration 5` → confirm `ADAPTER_FW02.40`, 2 modules × 85 pts @ ~91 Hz.
   - Live 2-finger split Rerun viewer: `paxini-grip viewer --calibrate`.
   - **Weight check (next):** press a known 100 g / 200 g mass to confirm exact GEN4 N/LSB scale.
6. **Test:**
   - Collect the **4 factory classes** (Fresh optimal, Stale/leathery, Underbaked/gummy, Hidden internal defect) on both whole crusty rolls (crust-up) and cut slices (crumb-up).

## Updated timeline to Sun 20 Dec
| Day | Goal | Tasks |
|---|---|---|
| **Thu 10 – Fri 11 Dec** | Hardware & sensor bring-up | **DONE:** GEN4 board `ADAPTER_FW02.40` streaming 2×85 taxels @ 91 Hz + split 2-finger Rerun viewer working. Next: finish mechanical parts (slide/lead-screw, DC jack, aluminium bar, L-brackets), wire Uno + CNC Shield, flash `-e uno`, do known-weight scale check + pilot presses on crusty bread |
| **Sat 12 Dec** | Rig motion + glove | Finish upright rig + V-cradle. Verify `steps_per_mm=200`, `ZERO`, `MOVE`, `AACC` in air. Assemble wearable glove (Board 2) and test whole-baguette pinch |
| **Sun 13 – Tue 15 Dec** | Real bread dataset (4 classes) | Daily presses on one baguette/roll batch (Day 0 → Day 3+) plus underbaked/gummy & hidden-cavity samples. Measure crust crackle drops, F25, springback, and 85-taxel spatial variance |
| **Wed 16 – Thu 17 Dec** | Model + Factory Rerun QA | Train classifier on real data. Tune 4-class Factory Batch QA thresholds inside `paxini_grip/rerun_ui.py` (2-finger 3D surfaces + live forces + actionable alert & batch log) |
| **Fri 18 Dec** | Rehearsal ×3 | Full live run-through (Rig + Glove + hidden-defect reveal). Fix only what breaks |
| **Sat 19 Dec** | Backup & pack | Record backup video, bake/buy fresh + day-old + stale demo bread (same recipe), pack kit |
| **Sun 20 Dec** | **Competition Demo** | Show both tactile precision and clear manufacturer ROI |

## Shopping list
Details in [`hardware/shopping_list_final.md`](../hardware/shopping_list_final.md) · [`hardware/bom_final.csv`](../hardware/bom_final.csv).
