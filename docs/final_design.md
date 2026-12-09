# Final design: Paxini-Grip bread QA rig (decided 9 Dec 2026)

This design is the result of a seeded **simulation** study, `experiments/design_comparison/`. No hardware has been tested yet. Every number below is a model prediction, to be checked on Fri 11 Dec.

![headline](../experiments/design_comparison/results/headline_metrics.png)

## Decision in one paragraph
- **Build:** an upright T8 slide module (Claude's simplest mechanics) with **two GEN4 tips on VHB under an aluminium strip** (Claude's mount, which the data says is fine).
- **Controller:** an **ESP32 + TMC2209** instead of the ZK-SMC02. It costs the same or less, and our firmware already streams position.
- **Each test:** touch off the slice, park 2 mm above it, and press to **25 % of the measured thickness (6.25 mm on a 25 mm slice) at 1.7 mm/s**, which is AACC 74-09 / AIB.
- **Readout:** firmness is the force at 25 % strain from a **fitted** contact point. Do **2 presses per sample**.
- **Predicted results** (simulation):

| | Our final design | Claude's rig |
|---|---|---|
| Fresh/1-day/2-day accuracy | 97.9 % | 82.4 % |
| Test-retest CV | 4.2 % | 24.6 % |
| False pass/fail | 3.9 % | 17.9 % |

## Decisions and the evidence for each
| Decision | Chosen | Evidence from the simulation | Claude's version kept? |
|---|---|---|---|
| **Firmness depth reference** | F at 25 % strain measured from the fitted surface, not peak force at the end of a fixed stroke | The single biggest factor. A fixed stroke turns slice error into depth error: CV 24.6 %, versus 8–10 % with any surface-referenced readout | No |
| **Motion controller** | ESP32 + TMC2209 streaming pos_mm | On firmness alone it's equivalent: the ZK-SMC02 with good analysis gets 97.1 %, CV 4.6 %. The ESP32 adds springback precision (SD 0.022 vs 0.030), thickness measurement (hand-cut slices then need no guide), programmed TPA/stickiness/gripper, and a log. It costs ¥28–62 against about ¥45–75 for the ZK-SMC02 plus a separate driver | Changed, but **the ZK-SMC02 is an acceptable fallback** if it has already been bought. Use the A-best analysis (`C6`/`A_best`) |
| **Depth** | 25 % of measured thickness, nominally 6.25 mm | +4.6 pp and CV 24.6 → 18.1 % in Claude's scheme. Signal goes from 10.4 to 12.5 LSB per tip on fresh bread. It is also the published standard | No (5 mm → 6.25 mm) |
| **Stroke** | Firmware preset `AACC`: pre 2 mm + depth + 1 mm margin, 1.7 mm/s, return | The 1 mm margin covers the touch-off threshold lag of about 0.86 mm on fresh bread | — |
| **Mount** | 3M VHB under a 3 × 20 mm aluminium strip | VHB vs rigid: ≤ 1 pp and ≤ 0.1 pp CV, even with VHB half as stiff | **Yes** |
| **Slice prep** | Hand-cut is fine *with* thickness measurement. A slicing guide is optional (¥20–40) and needed only on the ZK-SMC02 fallback | Final hand-cut 97.6 %, CV 4.2 %, the same as with the guide. Without thickness measurement the guide is essential (CV 24.6 → 8.1 %) | Yes (hand-cut) |
| **Contact detection** | Fit F^(1/1.2) against position and extrapolate to 0 N. The 0.1 N threshold is kept as a fallback | Removes the 0.86 mm threshold lag. In accuracy it's equivalent to the threshold, so it's a robustness choice | Partly |
| **Tips / presses** | 2 tips × 2 presses (or 4 tips in one stroke) | 1 tip costs −6.3 pp. A second press cuts CV from 6.0 % to 4.2 % and false pass/fail from 4.8 % to 3.9 % | 2 tips: yes |
| **Evenness** | Tip-to-tip difference, not the taxel map | At the assumed 0.1 N/LSB, only about 9 % of taxels are non-zero on fresh bread | No |
| **Home switch** | Fit it (¥3) but don't depend on it. `ZERO` + `calibrate-platform` workflow | Thickness needs a platform reference, not a switch | — |

## Board / tip allocation (3 boards × 2 tips) on the 3-day timeline
| Board | Phase 1 (Thu 10 – Sat 12 Dec) | Phase 2 (by the Dec 20 demo) | Why |
|---|---|---|---|
| **1** | Press head, 2 tips at 30 mm pitch | Same | The core instrument, which the simulation backs |
| **2** | **Spare / second press pair.** If time allows, put 4 tips on the strip so one stroke gives the "2 presses" benefit | Servo pinch gripper (squeeze demo) if phase 1 is done by Sun 13 | The simulation can't put a value on the squeeze test. The 4-tip option has a measured benefit (CV 6.0 → 4.2 %) and costs nothing |
| **3** | Handheld baker probe: printed shell, USB to a laptop | Field data in Vietnam and Indonesia | Cheapest way to collect labelled data. Also the spare |

## Camera
It's a phase 2 item for Dec 14–18: a ¥60–150 UVC webcam and a ring light. It measures crust colour and crumb structure, which are mostly set at baking (an assumption that hasn't been simulated). Touch measures staling. The camera helps the demo and catches baking defects, but the freshness classification doesn't need it.

## Build steps (final)
1. **Frame:**
   - Bolt the slide module upright to a 2020 post on the base plate.
   - Put the food-safe board under it.
2. **Mount the tips:**
   - Cut the aluminium strip to 100 × 20 × 3 mm and drill 2 × M4 to the carriage.
   - Clean with IPA. VHB-tape the 2 GEN4 tips pad-down at 30 mm pitch, then press firmly for 30 s. VHB reaches full strength in 24 h, but light use after 1 h is OK.
   - Fit food-safe caps.
3. **Electronics:**
   - ESP32 + TMC2209 on the expansion board, 12 V through the E-stop.
   - Home switch at the top (optional).
   - USB from the ESP32 and from board 1 into the hub.
4. **Firmware:**
   - Flash with `pio run -e esp32dev -t upload`.
   - `SET steps_per_mm 400` for T8×8 at 1/16 stepping (800 for T8×4).
   - Check: `MOVE 10 5`, then measure with a ruler (10.0 ± 0.1 mm).
5. **Zero:**
   - Jog until the tips sit about 1 mm above the bare platform, then send `ZERO` (or `HOME` if the switch is fitted).
   - Run `paxini-grip calibrate-platform`, which saves `data/platform.json`.
6. **Sensor:**
   - `paxini-grip sniff --port …` to identify the GEN4 protocol.
   - Tare.
   - Check with weights: 100 g = 0.98 N on each tip.
7. **Test:**
   - `paxini-grip run aacc --rig-port … --sensor-port …` twice per slice, at different spots. Mock: `paxini-grip run aacc --mock`.
   - The output gives F25 per tip, springback, and the measured thickness.

## 3-day plan and on to Dec 20
| Day | Goal | Tasks | Check against the simulation |
|---|---|---|---|
| **Thu 10 Dec** | Order and first assembly | Order the Taobao list below (arrives Fri–Sat). Use anything already in hand: slide, ESP32, Paxini kit. Flash firmware, check steps/mm, run sniff on GEN4. Buy 6 loaves of the same brand (baked Thu); keep 3 for Sat | — |
| **Fri 11 Dec** | First real presses | Mount the tips with VHB, calibrate the platform, weight-check. AACC on 3 fresh loaves × 2 slices × 2 presses | Fresh F25 per tip ≈ 0.5–0.8 N (10–16 LSB). Test-retest CV ≲ 6 %. Contact lag ~0.9 mm (`firm_contact_thr_mm − firm_contact_mm`) |
| **Sat 12 Dec** | Staling signal + handheld | Re-test Thursday's loaves (now 2 days old) and Friday's (1 day). Print and assemble the handheld (board 3) | F25 ratio 2-day/fresh ≈ 1.5–3.4×. Springback falls with age. If the CV is much worse than 6 %, check slice flatness and VHB first |
| Sun 13 – Wed 16 | Demo features | Board 2: 4-tip strip *or* servo gripper. Camera + ring light (optional). Pass/fail thresholds from real data | — |
| Thu 17 – Fri 18 | Baker data | Handheld sessions. Retrain the classifier on real data | — |
| Sat 19 | Rehearsal | Full demo run, mock fallback ready | — |
| **Sun 20 Dec** | **Demo** | — | — |

## Shopping list (final, merged, lowest cost)
Everything is in `hardware/shopping_list_final.md`. All prices are Taobao **estimates** (±30 %).
- Phase 1 essentials (press + handheld): **≈ ¥ 369–700**
- Phase 2 add-ons (camera, gripper, slicing guide, load cell): ≈ ¥ 221–500
