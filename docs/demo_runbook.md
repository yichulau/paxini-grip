# Demo runbook: 20 December 2026

## The story (60 seconds — Manufacturer Value First)
1. **"Cameras can't feel bread, and lab texture analyzers cost \$25,000 and destroy the loaf."** Hold up two visually identical crusty rolls/baguettes (fresh crisp vs. leathery/stale or hidden internal cavity): *"To a camera, these look identical. To a bakery, shipping the bad batch costs 5–15% in retail returns."*
2. **"Why Paxini's 85-taxel 3-axis array—not a \$5 load cell?"** One 3-second gentle press with 2 GEN4 fingertips (170 taxels @ 91 Hz) measures **crust crispness (micro-fracture crackle + shear)**, **elastic recovery (underbaked/gummy vs. fresh)**, and **spatial crumb uniformity (hidden hollow pockets)** — **non-destructively on whole loaves**.
3. **Live on Rig (Board 1 — Benchtop QC Standard):** Press fresh vs. stale/leathery vs. hidden-defect crusty bread. Show the **2-finger split 3D tactile surface maps**, force-vs-depth hysteresis loop, and **actionable factory verdict** (`PASS` / `REJECT — Stale` / `ALERT — Underbaked` / `WARN — Hollow Crumb`).
4. **Live on Glove (Board 2 — Line-Side Audit Tool):** Slip on the 2-finger glove and squeeze a whole roll right off the tray — same calibrated standard as the Rig so any Day-1 worker feels with a head baker's consistency.
5. **ROI close:** *<\$1k hardware · 3 seconds per loaf · 0% wasted product · catches oven & proofer drift in Batch 1.*

## Minimum acceptable demo (the 100 % target)
| # | Item | Done when |
|---|---|---|
| 1 | Uno + CNC Shield rig runs `ZERO` and `AACC` / `PRESS` reliably | 10 presses in a row with no stall |
| 2 | Live 2-finger 85-taxel 3D surfaces + force curves + Factory QA card | 100% Rerun viewer (`paxini-grip viewer --calibrate`) updates live @ ~91 Hz |
| 3 | Clear tactile separation across bread conditions | Fresh crispy vs. leathery/stale (and gummy/defect) differ clearly (>3× noise) |
| 4 | Actionable Factory QA verdict (`PASS` / `Stale` / `Underbaked` / `Hollow`) | Correct on the demo crusty rolls/baguettes |
| 5 | Backup video + mock mode | Recorded on Dec 19 |

## Stretch goals (toward 110 %)
* **Hidden-defect reveal:** two visually identical rolls/slices where one has a hidden cavity underneath — 85-taxel map + left-vs-right tip delta catches it immediately.
* **Crust crispness index:** live count of 91 Hz micro-fracture drops + shear spikes on fresh crispy baguette vs. smooth rubbery curve on a 6-hour/day-old one.
* **Wearable Glove live pinch (Board 2):** beep at 1 N, 2 s hold, live verdict compared against the Rig's benchmark number.
* **TPA / Hysteresis loop:** loading vs. unloading curve showing elastic recovery % (springy fresh vs. permanently dented gummy crumb).
* **Baker agreement plot:** model grade vs. baker ratings.
* Optional camera side-by-side ("Camera sees identical crust; Paxini feels the difference").

## Kit list (pack on Dec 19)
Upright Uno + CNC Shield rig (with V-cradle on chopping board), 12 V 6 A PSU + DC jack, laptop + charger, USB-C hub, **2 verified USB data cables** (no charge-only e-marked C-to-C cables!), spare A4988 driver, Paxini Board 1 (rig) + Board 2 (glove) + Board 3 (spare) + 6 GEN4 fingertips, nitrile glove + medical tape + velcro strap, bread knife, cutting board, wipes, extension lead, and a printed one-page manufacturer ROI sheet.

**Bread:** crusty artisan baguettes / rolls (same recipe/bakery):
- **Fresh optimal** (baked that morning — crisp crust, airy springy crumb)
- **Leathery / Stale** (1–2 days old — visually similar crust, rubbery/firm)
- **Underbaked / Gummy** (steamed/moistened sample — stays dented)
- **Hidden defect** (hollow pocket scooped from underside — looks 100% identical on top)

## Timeline on the day
| T- | Action |
|---|---|
| 90 min | Set up rig + V-cradle, power 12 V, verify Uno (`pio device monitor -b 115200` → `ZERO` → `MOVE 5 2`). Run `paxini-smoke --port /dev/cu.usbmodem* --calibrate --duration 5`: confirm `ADAPTER_FW02.40`, 2 modules × 85 pts @ ~91 Hz |
| 60 min | Launch 100% Rerun split 2-finger viewer (`paxini-grip viewer --calibrate`). Run one test press on a spare roll |
| 45 min | Stage the 4 demo samples (fresh, stale, gummy, hidden-defect). Re-calibrate sensors in free air |
| 30 min | Dry run of the full 4-minute script (Rig + Glove). Keep backup video ready in a second window |
| 0 | Demo |

## Live script (4–5 min)
1. **The hook (30 s):** Hold up two identical-looking crusty rolls. Ask judges which one is fresh vs. defective — cameras can't tell.
2. **Fresh whole roll (crust-up in V-cradle):** Run press → point at **crust crackle spikes**, springback recovery, and balanced 2-finger 85-taxel heatmaps → **`PASS — Optimal`**.
3. **Stale / leathery roll:** Same press → higher force, smooth rubbery curve (no crisp fracture), slower recovery → **`REJECT — Stale (Shelf-life risk)`**.
4. **Hidden defect / gummy sample:** Press → point at the **asymmetric 2-finger 85-taxel pressure maps** (one finger / zone drops out over the cavity, or crumb fails to rebound) → **`WARN — Hollow Crumb (Check proofer)` / `ALERT — Underbaked (Check oven)`**.
5. **Glove pinch (Board 2):** Put on the glove, pinch a whole roll off the tray → beep at 1 N, 2 s hold → show line-side pass/fail calibrated to the Rig.
6. **Business close (30 s):** Non-destructive whole-loaf QA, <\$1k vs \$25k lab analyzer, catches oven/proofer drift in Batch 1.

## Fallbacks (decide quickly, don't debug on stage)
| Problem | Fallback | Command |
|---|---|---|
| Rig stalls or won't move | Switch straight to **Glove / handheld press** with the live 2-finger 3D Rerun view | `paxini-grip viewer --calibrate` |
| Paxini board won't stream | Unplug & replug USB to reset MCU, or swap to Board 3 (spare) + verified data cable; worst-case play Dec 19 real backup video | `paxini-rerun --csv data/showcase/real_capture.csv` |
| Laptop dies | Backup video on phone + USB stick | — |
| Wrong model prediction live | Point directly to the live curve, crackle count, and 85-taxel heatmap delta | — |

## Sensor status (verified 11 Dec 2026)
Hardware is **GEN4** (`Paxini__Adapter`, USB CDC-ACM `28E9:018A`, `/dev/cu.usbmodem*`, firmware `ADAPTER_FW02.40`) with **2 × 85-taxel fingertips** (`Ring-Tip`, `Little-Tip`), **verified streaming at ~91 Hz via `paxini-sdk`** (`HighSpeedHandBoard`). See `docs/gen4_notes.md` for confirmed details and the remaining known-weight scale verification.
