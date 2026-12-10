# Glove vs rig (Monte Carlo SIMULATION, not hardware)

> **No glove exists yet.** Every number below is a model prediction. The rig half reuses the
> `design_comparison` study unchanged. The glove half adds a model of a human hand, which has **no
> measured data behind it**: every hand parameter is an assumption, swept in the sensitivity study.
> Treat the ranking and the size of each effect as the result, and the absolute percentages as
> predictions to check when the first glove squeezes exist.

```bash
python experiments/glove_vs_rig/glove_sim.py            # full study, seed 20261210, 120 loaves per age, ~8 min
python experiments/glove_vs_rig/glove_sim.py --quick    # 30 loaves per age, ~1 min
python experiments/glove_vs_rig/glove_plots.py          # redraw the PNGs from results/*.csv
```

Outputs are in `results/`: `results.csv` (headline + ablations), `levers.csv`, `sensitivity.csv`,
`run_meta.json` (every parameter), `diag.npz`, `run_log.txt` and four PNGs.

## What is compared (same simulated loaves, same seed)
| | What the wearer / machine does | What the software reads |
|---|---|---|
| **Rig** | `design_comparison` F_final, re-run: slide, touch-off, press to 25 % of the measured thickness at 1.7 mm/s, 2 presses | F at 25 % strain, springback, evenness. Reproduces 97.9 % / 4.2 % / 3.9 % exactly |
| **Glove, naive** | pinch to a comfortable depth, release | peak force |
| **Glove, force-target** | pinch until the laptop beeps at 1 N, react, hold about 2 s, release | contact patch at the beep (taxel count, spread), time from contact to 1 N, overshoot, force left after the hold, release shape. Computed by `paxini_grip/glove.py`, the same functions the live software runs |

Measurement protocol for both gloves: 3 squeezes averaged per measurement, 6 simulated wearers, and
the test and the retest are done by randomly chosen wearers (so wearer-to-wearer variation counts).
Metrics are those of `design_comparison`: 3-class accuracy (fresh / 1-day / 2-day, LDA, 5-fold CV
repeated 5 times, 95 % bootstrap CI over loaves), test-retest CV of the firmness reading, and wrong
pass/fail (threshold calibrated on half the loaves, tested on the other half). The glove has no
position axis, so its "firmness reading" is a ridge regression (out-of-fold) from its features to the
loaf's true F25. The rig reads newtons directly.

## Results (120 loaves per age, seed 20261210)
| | Accuracy (95 % CI) | Accuracy, unseen wearer | Fresh vs 2-day only | Test-retest CV | Wrong pass/fail | Firmness error (RMS ln) |
|---|---|---|---|---|---|---|
| **Rig** | **97.9 %** (96.4-99.1) | n/a | 100 % | **4.2 %** | **3.9 %** | 0.06 |
| **Glove, force-target** | **70.4 %** (66.2-74.6) | 67.2 % | 90.9 % | **16.0 %** | **11.6 %** | 0.19 |
| **Glove, naive peak force** | **61.8 %** (56.8-66.9) | 60.8 % | 92.1 % | **16.4 %** | **16.6 %** | 0.21 |

Per-class recall of the force-target glove: fresh 73 %, 1-day 67 %, 2-day 71 %. The 1-day class is the
problem, as it is for any single-number reading.

![headline](results/headline_glove_vs_rig.png)

### Which glove features carry the signal (ablation of the force-target glove)
| Features used | Accuracy | Fresh vs 2-day |
|---|---|---|
| all six | 70.4 % | 90.9 % |
| patch only (taxel count + spread at the beep) | 63.7 % | 89.4 % |
| everything except the taxel map | 63.2 % | 86.5 % |
| force left after the hold only | 56.5 % | 80.7 % |
| time to 1 N only | 55.1 % | 77.2 % |

Contact area at a fixed force is the one depth-independent stiffness signal a hand-held tip has, and
it only works if the taxel map is clean. At the repo's assumed 0.1 N/LSB with 0.02 N noise per taxel,
1 N spread over about 60 loaded taxels is below one LSB almost everywhere, so the map is mostly noise.

### What would make the glove better (`levers.csv`, `glove_levers.png`)
| Change to the force-target glove | Accuracy | Fresh vs 2-day | CV | Wrong pass/fail |
|---|---|---|---|---|
| L0 as above | 70.4 % | 90.9 % | 16.0 % | 11.6 % |
| L1 clean taxel map (0.02 N/LSB, 0.005 N noise) | 79.7 % | 99.0 % | 9.1 % | 7.3 % |
| L2 on-screen force-ramp pacing bar | 65.3 % | 92.2 % | 15.9 % | 11.5 % |
| L3 one trained wearer, model trained on them | 76.3 % | 96.1 % | 12.9 % | 9.1 % |
| L4 5 squeezes instead of 3 | 75.4 % | 96.8 % | 14.2 % | 8.2 % |
| **L5 clean taxels + one wearer + 5 squeezes** | **85.7 %** (82.1-89.1) | **99.4 %** | **7.6 %** | **2.8 %** |
| L6 L5 + pacing bar | 82.8 % | 100 % | 7.9 % | 4.0 % |
| L7 thumb-index gap sensor (extra hardware, 0.5 mm error) | 81.8 % | 98.9 % | 8.7 % | 5.1 % |
| L8 gap sensor + L5 | 85.8 % | 99.4 % | 6.6 % | 2.9 % |

The pacing bar does not help: pacing the force rate fixes the squeeze time, which removes the
time-to-1-N feature along with the speed confound. A gap sensor adds a depth reading but, at the
assumed 0.5 mm error, not more than a clean taxel map does, so it is not worth the extra hardware.

![levers](results/glove_levers.png)

### Sensitivity (`sensitivity.csv`, `glove_sensitivity.png`)
Every uncertain parameter x0.5 and x1.5, 60 loaves per age, so run-to-run noise is about +-4 points.
The force-target glove stays between 56 % and 78 % in every single-parameter case. It is moved most by:
the size of the real staling effect (`stale_ratio_d2`: 56 % at x0.5, 75 % at x1.5), the force-depth
exponent, loaf-to-loaf variation, and the taxel noise / resolution. Wearer parameters (speed spread,
reaction time, tilt, tremor) each move it by less than 5 points. The rig's own sweep is in
`design_comparison/results/sensitivity.csv`.

![sensitivity](results/glove_sensitivity.png)
![behaviour](results/glove_behaviour.png)

## Model of the hand (all ASSUMPTIONS, defaults in `glove_sim.py: Human`)
- **Pinch physics.** The slice is squeezed between two tips, so force follows the rig's law with the
  closing distance delta as the depth: F = F25 (delta / 6.25 mm)^n (25 / h)^beta, the same viscoelastic
  (QLV) loading and unloading. Both tips read the same force. Each tip's own indentation, which sets its
  contact patch, is a share of delta set by its local stiffness. Real thumb and index pads add compliance
  that this ignores.
- **Wearers.** 6 operators, each with a median closing speed (lognormal around 2.2 mm/s, sd 0.45),
  reaction time to the beep (0.15-0.40 s), finger-angle sd (4-12 degrees), tremor (0.04-0.18 mm at 8-12 Hz),
  slow sway (0.1-0.4 mm at about 1 Hz), release speed and depth creep during the hold. Per squeeze: speed
  varies 25 % (clipped to 0.5-5 mm/s), reaction time +-0.08 s, release timing +-0.25 s, depth creep
  +-0.12 mm/s.
- **Tilt.** Each degree costs 1.2 % of that tip's stiffness and shifts the patch centre 0.35 mm.
- **Force-target squeeze.** The beep fires when the mean measured tip force reaches 1 N. The wearer keeps closing for their
  reaction time, stops over 0.15 s, holds, and releases about 2 s after the beep.
- **Naive squeeze.** The wearer closes to a depth they choose by feel: median 10 mm of closing, 25 % scatter,
  and stiffer bread makes them stop shallower with gain 0.3 (0 = ignore the bread, 1 = squeeze to the same force
  every time, which would leave peak force with no information; the sweep covers 0.15-0.45).
- **Sensor.** As in the rig study: resultant 0.05 N/LSB, 83.3 Hz, 0.015 N noise, tare residual 0.02 N. On the
  glove the baseline drift is doubled (finger flexing loads the tip). Taxels: 0.1 N/LSB, 0.02 N noise,
  Hertz-like pressure under an R = 8 mm dome. **The taxel scale and noise are unverified for GEN4**, and
  the taxel coordinates are the rig study's 5 x 17 grid, not Paxini's.
- **Bread.** The rig study's loaves: fresh F25 0.75 N, staling x2.2 at day 2, loaf CV 12 %, spot CV 8 %,
  hand-cut slices.

## Limits of this study
- No real hand data. A trained baker may be steadier than the simulated wearers, or much less steady.
- 25 mm slices only, white pan bread only, one tip pair, no crust.
- Wearer-specific effects (a sweaty or gloved pad, finger length) are not modelled.
- Ridge-regression firmness for the glove versus a direct reading for the rig is a fair but not identical
  comparison. It favours the glove if anything, since the glove's regression is calibrated on the truth.
