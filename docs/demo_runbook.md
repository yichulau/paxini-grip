# Demo runbook: 20 December 2026

## The story (60 seconds)
1. "A baker knows bread is stale **by pressing it**. Cameras can't feel."
2. "Here are three Paxini fingertips on a press. One press gives us the baker's six senses of touch."
3. Live: **fresh vs. stale**, a firmness number, and a prediction on screen.
4. "Labels come from real bakers in Vietnam and Indonesia." Show the data table.
5. "Next: the same fingertips on a gripper grade bread while handling it."

## Minimum acceptable demo (the 100 % target)
| # | Item | Done when |
|---|---|---|
| 1 | Rig homes and does one `PRESS` reliably | 10 presses in a row with no stall |
| 2 | Live force-vs-depth curve for 3 fingertips + 52-taxel heatmaps | Dashboard updates during the press |
| 3 | Firmness F25 number | Fresh and stale differ clearly (more than 3× the noise) |
| 4 | Fresh / day-old / stale prediction | Correct on the fresh and stale demo loaves |
| 5 | Backup video + mock mode | Recorded on Dec 19 |

## Stretch goals (toward 110 %)
* **TPA panel** with springiness and cohesiveness bars: fresh vs. stale side by side.
* **Dough poke test** with the proof call (under / proofed / over) on three doughs.
* **Crust crispness:** count the force drops live, fresh baguette vs. a day-old one.
* **Crumb uniformity:** the three fingertips disagree on a loaf with big holes.
* **Baker agreement plot:** model grade vs. baker_rating from the VN and ID data.
* **Gripper demo:** three fingertips in a hand-held squeeze jig (no rig) streaming via `paxini-grip smoke`.
* Optional audio channel (phone mic) for crust crackle.

## Kit list (pack on Dec 19)
Rig, PSU and mains lead, E-stop, laptop + charger, powered USB hub, **2 spare USB cables**, spare ESP32 already flashed, spare TMC2209, the Paxini board + 3 fingertips + spare cable, film covers, gloves, bread knife, slice guide, cutting board, wipes, extension lead, and a printed one-page poster with the pitch table.

**Bread:** one loaf **baked that morning** (fresh), one from Dec 19 (day-old) and one from Dec 17 (stale), all the **same recipe**. Also bring a spare of each and dough in a sealed tub (for the poke test).

## Timeline on the day
| T- | Action |
|---|---|
| 90 min | Set up, power on, `pio device monitor` → `HOME`. Run `paxini-grip smoke --board high-speed --port <PXB> --calibrate` (or `paxini-smoke` from paxini-sdk): 3 modules streaming at ~80 Hz? |
| 60 min | `paxini-grip dashboard`, switch to Hardware mode, set the ports. Run one firmness test on a spare slice |
| 45 min | Slice the demo loaves (12.5 mm × 2) and bag them. Re-zero the sensors in free air |
| 30 min | Dry run of the whole script (fresh → stale → panel). Keep the backup video open in a second window |
| 0 | Demo |

## Live script (4–5 min)
1. **Fresh slice:** click *Firmness* and point at the curve and F25 (about 1 N).
2. **Stale slice:** click *Firmness*. The curve is steeper and F25 is about 3 N. "Same sensor, same press: 3× the force."
3. Click *Standard panel + predict* on a fresh spot. TPA runs, then it shows **freshness + grade**.
4. Point at the **taxel heatmaps**: "52 points per fingertip. A camera sees the surface; we feel the inside."
5. (Stretch) Dough poke → proof call. Crust → drop count.
6. Show the data table from the bakers and the model's agreement with them.

## Fallbacks (decide quickly, don't debug on stage)
| Problem | Fallback | Command |
|---|---|---|
| Rig stalls or won't home | Hand-held fingertip press: show the live heatmap only | `paxini-grip smoke --board high-speed --port <PXB>` (or paxini-sdk `paxini-rerun --port <PXB>`) |
| Paxini board won't stream | Dashboard in **mock mode**: "this is the simulator we built while waiting for hardware" | `paxini-grip dashboard --mock` |
| Laptop dies | Backup video on a phone and a USB stick | — |
| Wrong prediction live | Show the curve and number. Explain that the model is trained on N samples and point at the trend | — |
| Sensors read ~0 on fresh bread | Switch to the TPA (40 %) panel or a stacked 3-slice sample | `--thickness 37.5` |

**Replay real recordings:** recordings saved on Dec 15–19 are in `data/sessions/`. Run `paxini-grip features <file>` to show their numbers, or open the CSV in a notebook. Keep the best fresh, day-old and stale recordings in a `data/showcase/` folder and commit them (they're not gitignored).

## Day-by-day to Dec 20
| Date | Goal |
|---|---|
| Dec 9–10 | Order parts (BOM critical path). Confirm the board + cables with Paxini. Run `pytest` and the mock demo |
| Dec 11–12 | Sensors streaming with `paxini-grip smoke`. Pilot hand-press on bread: **check sensitivity** |
| Dec 12–13 | Assemble the rig. Flash the firmware. Check steps/mm with calipers. Run `HOME`, `PRESS` and `TPA` in air |
| Dec 13–15 | First real presses. Tune the surface finding and depth. Daily presses on one batch from day 0 to day 5 |
| Dec 15–17 | Bakers' CSVs in. `paxini-grip train --data data/sessions/features_panel.csv`. Polish the dashboard |
| Dec 18 | Full rehearsal ×3. Fix only what breaks |
| Dec 19 | Record the backup video. Pack the kit. Bake or buy the demo bread |

## Sensor generation

The sensors we received are **GEN4**. Before the first real run read `docs/gen4_notes.md` and do its day-one checklist (`paxini-grip sniff`), then add `--sensor-gen 4 --sensor-board serial --sensor-port P1,P2,P3` to the commands above. GEN4 over UART is unverified; the mock (`--mock --sensor-gen 4`) is not.
