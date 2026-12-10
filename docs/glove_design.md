# Wearable glove: secondary demo (decided 10 Dec 2026)

The rig stays the scored core. The glove is the extra that shows the same fingertips on a hand: it digitises
the baker's squeeze test. Everything below the simulation numbers is a design, not a measurement.
No glove has been built or tested.

![demo traces](img/glove_demo.png)
*Mock hand (not real data): three loaves squeezed by wearers with different speeds. The beep is at 1 N. Note how
the squeezes of one loaf differ in speed. That spread is the glove's main problem, see below.*

## Is it good enough for a demo? (simulation, `experiments/glove_vs_rig/`)
| | Accuracy (fresh / 1-day / 2-day) | Fresh vs 2-day only | Repeat-test CV | Wrong pass/fail |
|---|---|---|---|---|
| **Rig** | **97.9 %** | 100 % | **4.2 %** | **3.9 %** |
| **Glove, force-target** (the plan) | **70.4 %** | 90.9 % | **16.0 %** | **11.6 %** |
| Glove, naive peak force | 61.8 % | 92.1 % | 16.4 % | 16.6 % |
| Glove, force-target, best software case (clean taxel map, one wearer, 5 squeezes) | 85.7 % | 99.4 % | 7.6 % | 2.8 % |

**Honest reading.**
- The glove is **not a measuring instrument**. At about 70 % three-class accuracy and 16 % repeat-test CV it
  cannot replace the rig, and it should never be shown as if it competes with the rig's numbers.
- It **is good enough as a live demonstration of fresh versus stale** (91 %, and about 99 % in the best case),
  so long as the 1-day loaf is framed as "borderline" and the verdict is a trend bar, not a hard grade.
- The reason is physical. A hand has no position sensor. The rig knows how deep it pressed, so it can
  compute stiffness. The glove only knows force, time and taxel map, and the wearer's speed changes all three.
  The force-target protocol takes out the depth, which helps (+9 points over peak force), but the speed stays.
- The biggest unknown is the **taxel map**. With a clean map (0.02 N/LSB and 0.005 N noise) accuracy rises from
  70 % to 80 %, and to 86 % together with one trained wearer and 5 squeezes. At the assumed 0.1 N/LSB, 1 N
  spread over about 60 loaded taxels is mostly below one LSB. **Measure the real taxel resolution and noise on
  day one** (see the checklist).
- What does not help: an on-screen pacing bar (65 %, it removes the time-to-1-N signal) and a thumb-index gap
  sensor (82 %, no better than a clean taxel map, and it adds hardware).

## Hardware
Uses **board 2** and 2 GEN4 tips. Board 1 stays on the rig, board 3 is the spare. Board 2 is also the planned
gripper board, so the glove and the gripper cannot be used at the same time. Pick the glove.

```
 thumb pad tip ──FPC──┐
                      ├── board 2 (on the back of the hand / wrist strap) ──USB── laptop
 index pad tip ──FPC──┘
```

### Mounting
1. **Glove.** One thin nitrile-coated nylon or cotton work glove on the squeezing hand. Fit it snugly: loose
   fingertips let the tip slide. A glove that is too thick makes the pinch feel numb and lowers the repeatability.
2. **Tips.** Stick each tip pad-outward on the **fingertip pad** side of the glove finger (thumb and index) with
   a small square of 3M VHB. Clean the glove surface with IPA first. Press 30 s. Light use after 1 h, full
   strength after 24 h. VHB is already on the rig list; one roll covers both. The simulation says a VHB mount
   costs at most 1 point of accuracy on the rig, so a soft mount is acceptable.
3. **Cable routing.** Run each tip's FPC ribbon along the **back** of the finger to the back of the hand,
   held to the glove with a strip of medical tape every 3-4 cm, with a gentle loop at each knuckle so the
   ribbon does not pull when the finger bends. Never route it across the pad side.
4. **Board.** Strap board 2 to the back of the hand or the wrist with a Velcro strap. USB leaves the board
   towards the elbow and is clipped to the sleeve so its weight does not drag on the ribbons.
5. **Strain relief.** A cable tie around the glove at the base of each finger, loose enough to slide a finger
   under, takes the pull before the ribbon.
6. **Before every session:** tare with the hand relaxed and fingers apart, as the glove flexes the tips a little.

**Unknown that decides the layout:** the length of the vendor FPC ribbons. The rig design assumes they are short
(the board sits right on the tips). From the back of the hand to a fingertip needs roughly 10-15 cm. If the ribbons are
shorter, ask Paxini for longer ones, or move the board onto a **finger-mounted bracket** and put the USB lead on
the wrist. Measure them first.

## Software (`paxini_grip/glove.py`, `paxini-grip glove`, `scripts/glove_demo.py`)
A squeeze runs like this:
1. The wearer presses Enter, and **pinches the slice slowly** between thumb and index.
2. When the mean tip force reaches **1 N**, the laptop plays a **beep** (`--target` to change).
3. The wearer holds. After **2 s** it beeps again, and the wearer releases.
4. The software extracts the features:
   - `glove_patch_n`, `glove_patch_spread_mm`: taxels loaded and spread of the loaded patch **at the beep sample**.
     The wearer's reaction time does not matter, because the patch is read when the sensor crosses 1 N.
   - `glove_t_rise_s`: time from contact (0.1 N) to 1 N.
   - `glove_overshoot`: peak force after the beep / 1 N.
   - `glove_relax_ratio`, `glove_relax_rate_s`: force left at the end of the hold / peak, and its decay rate.
   - `glove_unload_shape`: shape of the release curve.
   - `glove_balance`: thumb versus index force, which should match.
5. A **quality check** rejects squeezes that would mislead the classifier and says why:
   too fast (under 1 s to the beep), too slow (over 12 s), pressed past the beep (peak over 2.5 N), hold cut short,
   tips unevenly loaded.
6. After 3 usable squeezes (`--squeezes`), the features are averaged and a classifier gives the verdict
   (fresh / day-old / stale; pass if not stale, the same bands as the rig).

```bash
paxini-grip glove --mock --age-h 80 --train-mock 30                 # whole chain without hardware
paxini-grip glove --model models/glove.joblib --out data/sessions/glove     # live: board 2's port from hardware/boards.json (role grip)
python scripts/glove_demo.py                                          # three-loaf mock demo + PNG
```

**The shipped classifier is trained on mock squeezes and means nothing for real bread.** The mock hand
is much tamer than the simulated wearers (it scores over 90 % because the mock bread is cleaner than the simulation's),
so ignore that number. Train a real model from labelled squeezes (`GloveClassifier().fit(df, labels)` with
`mock_glove_dataset`'s columns: the `GLOVE_FEATURES`). **Train it on the person who will do the demo**: one trained wearer is worth
+6 points in the simulation.

## Demo protocol (at the stand, about 90 s)
1. Rig first, as in `docs/demo_runbook.md`. The glove is the encore.
2. Three loaves of the same brand: fresh, 1-day, 2-day. Cut 25 mm slices (hand-cut is fine).
3. The demo wearer, **the same person who trained the model**, squeezes each slice 3 times to the beep. Aim for
   2-6 s to the beep. The terminal shows the beep events, the quality check and then the verdict
   (`paxini-grip glove`). **A live force plot on screen is not built yet**; `scripts/glove_demo.py` draws the traces
   afterwards, and the dashboard could be extended if there is time.
4. Put the rig's number for the same slice next to it. The two should agree (the rig is the reference).
5. Hand the glove to a judge: they squeeze and see the verdict. Unseen wearers drop accuracy by about 3 points
   in the simulation, so expect more `redo` messages.

## The pitch for industry judges
- "A baker decides if bread is fresh by **squeezing it**. We put Paxini tactile fingertips on a glove and **turn
  that squeeze into a number**."
- Why touch beats optical or acoustic here: staleness is a change in **crumb firmness and elasticity**, which
  a camera can't see and a microphone can't hear. Taxels give a contact patch, force, and relaxation in one squeeze.
- "The rig is the calibrated instrument: 98 % in simulation with a controlled press. The glove is the
  baker's hand-held version for the field. It's less exact, about 90 % between fresh and stale, and we say
  so." Judges respect a stated limit more than a claimed 100 %.
- Data link: baker squeezes in Vietnam and Indonesia, with the glove, become labelled data for the next model.
- The same board and tips as the rig, so no new sensor cost.

## Risks
| Risk | Effect | Mitigation |
|---|---|---|
| **Wearer speed and force vary** (the main one) | Accuracy 70 % instead of 98 % | Force-target beep, quality check, 3-5 squeezes, one trained wearer, rig as the reference |
| **Taxel map is noisy or coarse** | Contact-patch features lose most of their signal (70 % versus 80 % clean) | Measure resolution and noise on day one. If it's poor, rely on time and relaxation features and say the glove shows a trend |
| **FPC ribbon too short** | Cannot reach from hand to fingertip | Measure now. Ask Paxini for longer ribbons or use a finger bracket |
| **Cable pull and flex** | Baseline drift, a tip peels off | Back-of-finger routing, loops at the knuckles, strain relief, tare before each sample |
| **VHB peels** on a flexing glove | Tip comes off mid-demo | Clean with IPA, 24 h cure, a spare glove prepared, a tape over-wrap if it creeps |
| **Hygiene** | Bread touches the tips | Disposable gloves over the work glove if the bread will be eaten. Not needed otherwise |
| **Board 2 clash** | Gripper demo and glove cannot run together | Decide now: glove |
| **Sensor-generation protocol unknown** | Nothing reads | Same as the rig: `paxini-grip sniff` first |
| **Unmodelled hand effects** | Real accuracy differs from the simulation | First real glove squeezes Sat 12 Dec. Compare the force-versus-time shape and the CV with the simulation, and trust the real data |

## Day-one checks for the glove (once a board and a tip are in hand)
1. Measure the ribbon length and the tip size.
2. Tare, then press the tip on a flat weight of about 100 g: confirm 1 N reads 1 N (resultant 0.05 N/LSB).
3. Press a tip with about 1 N on a flat surface and print the taxel frame: record the **smallest non-zero step
   (the taxel LSB) and the noise of an unloaded taxel**. This decides between 70 % and 80 % accuracy.
4. Squeeze a slice with the glove 10 times, slowly then quickly, and plot force versus time. The shape (ramp, overshoot, relaxation) must
   match `docs/img/glove_demo.png`. If not, fix the model before the demo, not after.
5. Collect labelled data from the demo wearer on fresh, 1-day and 2-day slices (3 loaves per age), then train
   the real classifier.
