# Design rationale: Paxini-Grip bread QA station

*For industry judges. What the station is, why it is built this way, and how each functional test produces a number.*

![assembly](../hardware/img/assembly_overview.png)

## 1. The problem
Bakeries in Vietnam and Indonesia judge bread and dough by hand. A baker presses a loaf, squeezes a roll and pokes the dough. That works, but it can't be logged, compared across shifts, or taught to a new hire. Lab texture analysers (TA.XT class) cost ¥100k or more, need a trained operator, and give one force number. They don't show *where* on the probe the force is.

**Paxini GEN4 fingertips** measure force with a spatial map: 85 taxels per tip, plus a 3-axis resultant at about 83 Hz. Put them on a rigid, repeatable motion stage and you get a low-cost tactile texture analyser that also copies the baker's own gestures.

## 2. Why a single-axis press (and not a robot arm)
| Requirement | Press (chosen) | 6-DoF hobby arm (e.g. SO-ARM101) |
|---|---|---|
| Repeatable depth (AACC needs 25 % strain to ±0.1 mm) | T8 lead screw + stepper: ~0.01 mm resolution, rigid | Servo backlash ~1–2 mm, compliant links |
| Constant speed (1.7 mm/s) | Trivial on one axis | Needs trajectory planning |
| Force capacity | Lead screw self-locks; 10+ N easily | Hobby servos stall and droop under load |
| Cost | ≈ ¥ 616–1,250 total including camera, gripper and handheld | US$ 189–299 for the arm alone, still needing sensors and a fixture |
| Build time | ~1 week | Weeks of calibration |

Industry texture analysers are single-axis presses for the same reasons. The arm is listed only as an optional later add-on for automated sample loading (`docs/why_not_a_robot_arm.md`).

## 3. Using all six fingertips: three boards, three roles
Paxini delivered **3 GEN4 boards × 2 fingertips**. Each board has one job:

| Board | Where | Tests | Why there |
|---|---|---|---|
| **1: press** | Two tips side by side (30 mm pitch) on the Z head | Firmness (AACC 74-09 style), TPA springiness and cohesiveness, stress relaxation, stickiness pull-off, crumb evenness | Two tips give two spots per stroke. The left/right difference is an evenness reading the single-probe TA.XT doesn't have |
| **2: gripper** | One tip on each jaw of a servo parallel gripper | Squeeze (roll or slice compressibility, relaxation, jaw balance) | Copies the baker's squeeze. The tips sense the force, so a ¥30 servo becomes a force-limited gripper |
| **3: handheld** | 3D-printed pen with the board inside, USB to a laptop | Field data: the baker's own poke/press at the bakery | Collects labelled data where the bread is made, and doubles as a spare |

All three boards and the ESP32 share one 7-port powered hub. The layout lives in `paxini_grip/config.py::BOARDS` (override with `hardware/boards.json`).

## 4. How each functional test works

### 4.1 Firmness (board 1): AACC 74-09 style
1. Home, then step down 0.1 mm at a time until either tip reads ≥ 0.1 N. That is the surface.
2. Back off 2 mm, then compress at **1.7 mm/s** to **25 % of the 25 mm slice (6.25 mm)**.
3. **Firmness = F25**, the mean Fz per tip at 6.25 mm. The two tips also give `|P0−P1|/mean`, which is the evenness.
4. Pass/fail: F25 inside the band in `PASS_FAIL["firmness"]`.

### 4.2 Texture Profile Analysis (board 1)
Two 40 % compressions with a 5 s pause. From the two force peaks and areas we compute hardness, **springiness** (second-cycle height over first), cohesiveness, chewiness and resilience. These are the standard Bourne/Szczesniak TPA parameters. Springiness drops as bread stales.

### 4.3 Stickiness pull-off (board 1): Chen–Hoseney style
1. Press 2 mm into the dough at 0.5 mm/s and hold 0.1 s.
2. Retract 4 mm at 0.5 mm/s (`STICK` firmware command).
3. When dough clings to the capped tip, the GEN4 **signed resultant Fz goes negative**. Peak tension is the stickiness; the area under it is the adhesion work (N·mm).
4. Each taxel only measures compression, so the map shows contact while the resultant shows the pull.
5. **This must be confirmed on hardware** with a capped tip on sticky dough. The simulator has no adhesion model.

### 4.4 Squeeze (board 2)
1. The jaws close at about 2 mm/s.
2. The host reads both jaw tips and sends `GHOLD` when the mean Fz reaches the limit (3 N by default). The servo itself has no force sensing.
3. The tips hold for 2 s, then `RELEASE`.
4. Features: **stiffness (N/mm)** from the loading slope, deformation travel, % relaxation during the hold, and jaw balance.
5. In the mock, a stale roll is about 2× stiffer and deforms half as far.

### 4.5 Handheld probe (board 3)
The baker presses the probe into the bread as usual. Each press is recorded with site, baker and sample ID. Features: peak force, rise time, hold steadiness (CV), and tilt between the two tips, which tells you whether the probe was held flat. These recordings become the labelled training data for the classifier, collected where the bread is made.

### 4.6 Vision (USB camera above the platform)
Fixed-exposure 1080p camera, LED ring light, calibrated against a grey card and a ruler.
- **Crust colour:** the loaf is segmented (Otsu on saturation). We take mean CIE **L\*a\*b\*** and the **browning index** BI = 100(x−0.31)/0.17, with x = (a\*+1.75L\*)/(5.645L\*+a\*−3.012b\*).
- **Crumb cells** (cut slice): CLAHE, then adaptive threshold, then connected components. We report cell count, mean cell area (mm²), cell-area CV (evenness) and porosity.
- **Size/shape:** largest contour gives width, height, area, aspect ratio and solidity.

### 4.7 Fusion: vision vs touch
The dashboard puts each camera metric beside the touch metric that answers the same baker question:

| Question | Camera | Touch |
|---|---|---|
| Is the crumb even? | Cell-area CV | Tip-to-tip force CV |
| Is the crumb open? | Porosity | F25 |
| Is it baked right? | Browning index | TPA springiness |
| Is it stale? | L\* (barely changes) | **F25 rises sharply** |
| Is the dough sticky? | — | **Pull-off force** |

The camera is fast and non-contact. Touch measures what the camera can't: firmness, staling and stickiness. The overall verdict passes only if **every touch test and every vision band passes**. The classifier (random forest, freshness and 1–5 grade) is trained on TPA, relaxation, squeeze and vision features together.

## 5. Safety and hygiene
- Food-safe silicone/TPU caps on all six tips.
- Removable food-safe platform. PE film for dough.
- E-stop cuts motor and servo power, and the jaws open.
- 12 V never reaches the Paxini boards, which are USB-powered.

## 6. What is still assumed
Fingertip body size, servo angle-to-width calibration, camera mm/px, and every pass/fail band are first guesses. They are listed in `hardware/mechanical.md` and are calibrated on day 1–2 against baker ratings.
