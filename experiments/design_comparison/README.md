# Design comparison: Claude's lowest-effort poke rig vs our press (Monte Carlo SIMULATION)

> **This is a simulation study, not a hardware measurement.** No rig exists yet. The model is
> grounded in published bread-texture data and real component specs. Every parameter that isn't
> pinned down is varied ±50 % in a sensitivity study. Treat the absolute numbers as predictions to
> check on Fri 11 Dec. The *ranking* and the size of each factor's effect are the main results.

```bash
python experiments/design_comparison/simulate.py            # full study, seed 20261210, ~8 min
python experiments/design_comparison/simulate.py --quick    # 30 loaves/age, ~15 s
```

The outputs go to `results/`: `results.csv` (headline), `sensitivity.csv`, `run_meta.json` (all
parameters) and the PNGs. Every config sees the **same simulated loaves, slices and noise**
(common random numbers), so the differences between configs come from the design alone.

## Study design
- **Samples:** 120 loaves per age (fresh, 1-day, 2-day white bread) = 360 loaves.
- **Measurements:** each loaf is measured twice (test and retest) on newly cut slices at new spots, giving 720 measurements per config (1,440 with 2 presses).
- **Physics:** each press is simulated at 250 Hz. It is then sampled the way the sensor sees it, and features are extracted the way each design would do it.

### Bread model (per fingertip)
| Element | Model | Grounding |
|---|---|---|
| Loading | F = F25 · (d/6.25)^n · (25/h)^β, with n = 1.2 and β = 1 | Foam plus dome contact (n between 1 for foam and 1.5 for a Hertz dome). β mixes depth-controlled and strain-controlled behaviour; both n and β are varied ±50 % |
| Fresh F25 | 0.75 N per tip | A TA.XT with a 36 mm probe reads about 3 N on fresh white pan bread; the fingertip contact area is roughly ¼ of that. This matches Claude's 0.5–1 N per tip estimate |
| Staling | F25 ×1.6 at day 1 and ×2.2 at day 2 (Avrami, about half the change in 24 h) | Foods 2024, 13, 224 (Table 4): wheat bread hardness 293 ± 50 g fresh → 995 ± 111 g at 2 days (3.4×). Commercial bread with emulsifiers stales more slowly (about 1.5×), so 2.2× is the midpoint; the ratio is varied ±50 % |
| Viscoelasticity | Quasi-linear viscoelastic (Fung), G = (1−g1) + g1·e^(−t/3 s), with g1 = 0.40 / 0.52 / 0.56 for fresh / 1-day / 2-day | Masmoudi et al., Turk. J. Sci. Technol. 2015: hold-to-peak force ratio 0.45 → 0.28 → 0.24 over day 0 / 1 / 2 |
| Recovery | Unloading F ∝ ((d−s)/(cmax−s))^1.8, with residual dent s(t) = cmax(1−Rf) + cmax(Rf−Ri)e^(−t/1 s) | Ri follows TPA resilience, 0.49 → 0.26 at day 2; Rf follows springiness, 0.94 → 0.88 (Foods 2024 Table 4). The size of this change (`rec_delta`) is varied ±50 % |
| Variability | Loaf-to-loaf CV 12 %, spot-to-spot CV 8 %, loaf SD 0.03 on recovery | The Foods 2024 hardness CV is 11–17 % (n = 8, spots included) |
| Crumb texture | Lognormal σ = 0.3 per taxel (air cells), Hertz-like pressure under a dome of R ≈ 8 mm | Assumed |
| Slices | Hand-cut thickness SD 1.25 mm, taper 0.03 mm/mm; slicing guide 0.30 mm, 0.008 mm/mm | The brief gave 1–1.5 mm for hand cutting |

### Sensor model (Paxini GEN4)
- Resultant force is int16 at **0.05 N/LSB** (from a third-party GEN4 reader).
- Sampling is **83.3 Hz** with 1 ms timing jitter.
- White noise is 0.015 N rms. After taring, the residual offset is 0.02 N SD, with drift of 0.002 N/s SD.
- Taxels are **uint8 at 0.1 N/LSB**, 85 per tip. This scale is an assumption; GEN4 taxel scaling hasn't been verified.

### Motion models
- **A: ZK-SMC02-style.**
  - Trapezoid motion at 100 mm/s².
  - Systematic speed error, uniform ±3 %, from integer rpm/pulse rounding, plus 0.3 % jitter per press.
  - An unknown reversal dwell of 30 ± 10 ms.
  - The open-loop start height wanders by 0.03 mm·√n.
  - The laptop sees force only. Depth = 1.7 mm/s × time since contact, and the reversal is assumed to happen at the force peak.
- **B: ESP32 + TMC2209.** The commanded pos_mm streams at 100 Hz. The host clock-sync error is 3 ms SD, and the lead-screw error is 0.2 %.
- **Mount.**
  - VHB is modelled as a series spring of k = 30 N/mm with a 0.5 s Kelvin creep. That is 3M VHB 4991 (2.3 mm thick, compressive modulus about 0.5 MPa, an estimate) in series with a 3 × 20 mm aluminium strip cantilever.
  - The rigid printed head is k = 300 N/mm.
  - k_vhb is varied ±50 %.

### Feature extraction (as each design would actually do it)
- **Claude's design:**
  - Firmness = peak force at the end of a 10 mm stroke that starts 5 mm above a *nominal* 25 mm slice.
  - Contact = first sample ≥ 0.1 N.
  - Springback is taken from time.
- **Ours:**
  - Touch off the surface, park 2 mm above it, and press to 25 % of the *measured* thickness + 1 mm at 1.7 mm/s.
  - Contact = F^(1/1.2) fitted against position and extrapolated to F = 0.
  - Firmness = F at 25 % strain from that contact point.
  - Springback = the unloading curve extrapolated to F = 0.
- **Classifier:** linear discriminant analysis on [log firmness, springback, taxel evenness], 5-fold CV repeated 5 times.
- **Pass/fail:** "stale" means the loaf's true F25 is above the geometric mean of the fresh and 1-day F25. The threshold is calibrated on one half of the data and tested on the other, 20 times.

## Headline results (seed 20261210)
| Config | 3-class acc. | Firmness-only acc. | Cohen's d fresh→1d | Test-retest CV | Springback error SD | False pass/fail | Fresh signal (LSB) |
|---|---|---|---|---|---|---|---|
| **Claude baseline** (ZK-SMC02, 5 mm, VHB, hand-cut, peak) | **82.4 %** | 64.2 % | 1.32 | **24.6 %** | 0.083 | 17.9 % | 10.4 |
| + slicing guide | 85.6 % | 81.4 % | 2.84 | 8.1 % | 0.071 | 6.4 % | 10.5 |
| + rigid mount | 82.8 % | 65.1 % | 1.33 | 24.6 % | 0.082 | 16.3 % | 10.5 |
| + 6.25 mm poke | 87.1 % | 70.4 % | 1.67 | 18.1 % | 0.068 | 10.9 % | 13.1 |
| + 2 presses | 88.0 % | 63.7 % | 1.29 | 24.1 % | 0.090 | 17.3 % | 10.4 |
| 1 tip only | 76.1 % | 62.3 % | 1.29 | 26.3 % | 0.079 | 17.9 % | 10.4 |
| + read F at 5 mm on the *time* axis (fitted contact) | 91.4 % | 82.1 % | 2.82 | 9.9 % | 0.044 | 4.9 % | 9.3 |
| ESP32 stream, otherwise the same as Claude's | 90.4 % | 63.9 % | 1.37 | 23.9 % | 0.080 | 17.3 % | 10.4 |
| ESP32 + touch-off + F at 6.25 mm | 95.9 % | 78.6 % | 2.83 | 8.0 % | 0.022 | 6.7 % | 12.3 |
| ESP32 + touch-off + F at 25 % of measured h | 96.3 % | 81.4 % | 3.04 | 5.9 % | 0.022 | 3.6 % | 12.5 |
| **FINAL** (ESP32, 25 % of measured h, fitted contact, rigid, guide, 2 presses) | **97.9 %** | 85.2 % | 3.18 | **4.2 %** | 0.022 | 3.9 % | 12.5 |
| Final with VHB instead of rigid | 98.8 % | 84.9 % | 3.16 | 4.2 % | 0.022 | 4.4 % | 12.4 |
| Final, hand-cut (no guide) | 97.6 % | 85.1 % | 3.22 | 4.2 % | 0.022 | 4.0 % | 12.5 |
| Final, 1 press | 97.6 % | 81.6 % | 2.99 | 6.0 % | 0.022 | 4.8 % | 12.5 |
| Final, threshold contact | 98.7 % | 84.2 % | 3.12 | 4.1 % | 0.030 | 3.4 % | 14.2 |
| **ZK-SMC02 best practice** (guide, F at 6.25 mm on the time axis, fitted contact, 2 presses, VHB) | **97.1 %** | 84.4 % | 3.13 | **4.6 %** | 0.030 | 4.2 % | 12.3 |

With 360 loaves, the 3-class accuracy has a Monte Carlo uncertainty of about ±2 percentage points, so differences under ~2 pp are noise. Springback bias is about −0.06 for every config that uses the 0.1 N threshold and linear extrapolation; a constant bias can be calibrated out, so the table shows the SD. Claude's near-zero bias (−0.017) comes from two errors cancelling (the unknown dwell versus the threshold lag), not from accuracy.

## What mattered, and by how much
1. **How the firmness depth is referenced: the biggest factor.**
   - Claude's design reads peak force at the end of a fixed stroke that starts from a fixed height. Every millimetre of slice-thickness error becomes a millimetre of poke depth (5 ± 1.25 mm), so the test-retest CV is **24.6 %**.
   - Any one of these brings it to 8–10 %:
     - a slicing guide (8.1 %)
     - reading F at a set depth after the fitted contact, even on the *time* axis (9.9 %)
     - an ESP32 touch-off (8.0 %)
   - Combined, they bring it to **4–6 %**.
2. **Time-based depth is good enough for firmness.**
   - Speed bias (±3 %), reversal dwell and start-height wander made no measurable difference. In the sensitivity runs, `speed_bias_A` and `dwell_A` at ×0.5 and ×1.5 changed accuracy by ≤ 1–3 pp, which is within noise.
   - The ZK-SMC02 with good analysis (97.1 %, CV 4.6 %) is within noise of the final design (97.9 %, CV 4.2 %).
3. **What the ESP32 position stream adds:**
   - Springback precision: SD 0.022 versus 0.030–0.083.
   - Thickness measurement, which permits 25 % strain normalisation. With hand-cut slices, test-retest CV goes from 8.0 % to 5.9 %, and a slicing guide becomes unnecessary (final hand-cut = final with guide).
   - Programmed protocols: TPA, stickiness and gripper.
   - It costs about the same as the ZK-SMC02 path or less, since the ZK-SMC02 still needs a separate driver (see `docs/final_design.md`).
4. **The mount doesn't matter.** VHB versus rigid changed results by ≤ 1 pp and ≤ 0.1 pp CV. At k ≈ 15–45 N/mm and forces under 3 N, the foam compresses less than 0.2 mm. Claude's VHB-on-aluminium-strip is fine.
5. **Depth, 6.25 mm versus 5 mm:**
   - In Claude's scheme, 6.25 mm adds +4.6 pp accuracy, cuts test-retest CV from 24.6 % to 18.1 %, and raises the signal from 10.4 to 13.1 LSB.
   - Quantisation is not limiting: about 10–12 LSB on fresh bread with 0.015 N noise, and `lsb` ×1.5 costs ≤ 2 pp in the final design.
   - We use 25 % of the measured thickness, which is the AACC/AIB standard (6.2 mm at 1.7 mm/s on a 25 mm stack).
6. **Tips and spots:**
   - Going from 2 tips to 1 costs −6.3 pp accuracy and +1.7 pp CV.
   - Going from 1 press to 2 costs nothing in accuracy for the final design, but CV improves from 6.0 % to 4.2 % and false pass/fail from 4.8 % to 3.9 %.
   - 4 tips in one stroke is equivalent to 2 presses × 2 tips in this model.
7. **Taxel "evenness" is mostly empty at 0.1 N/LSB.** Only about **9 %** of the 170 taxels read above zero on fresh bread, because each taxel carries about 0.01–0.02 N. Use tip-to-tip differences for evenness until the real taxel scale is known.
8. **Contact threshold lag.** On fresh bread, the 0.1 N threshold fires about **0.86 mm** after true contact. Fitting the contact removes this lag. In practice it matters less than slice thickness does.

## Sensitivity (each of 17 parameters at ×0.5 and ×1.5, 60 loaves/age)
- The final design beats Claude's baseline in **all 34** perturbations, by 9.5–34 pp.
- The ZK-SMC02 best-practice config lands within about 0–4 pp of the final design in every case, and ties it in several.
- The biggest swings come from biology, not hardware:
  - staling ratio: Claude 73–88 %, final 93–97 %
  - loaf CV
  - fresh F25 level: at ×0.5, Claude drops to 61 % while the final design holds at 95 %, because a soft loaf gives only about 5 LSB
  - the size of the recovery change
- So the ranking is robust. The absolute accuracies depend on how fast the real bread stales.

## Limitations
- This is a simulation. Bread is modelled as a power-law quasi-linear viscoelastic material with a recovery law. Real crumb has crust edges, moisture gradients and a nonlinear densification region that this doesn't capture.
- The GEN4 taxel scale (0.1 N/LSB), the noise and the drift are assumptions. They should be checked on day 1 with weights.
- The springback-to-resilience mapping is an assumption. Springback carries a lot of the 3-class accuracy here (compare firmness-only accuracy against 3-class accuracy), so its discriminative power on real bread has to be confirmed.
- This study evaluates only the press (board 1). The gripper (board 2), the handheld probe (board 3) and the camera aren't modelled.
