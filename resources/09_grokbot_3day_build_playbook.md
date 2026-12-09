---
name: bread-qa-tactile
description: Use when building, testing or debugging a bread / bakery / soft-food quality-assurance rig that judges texture by touch, with PaXini (PX-6AX) tactile sensors or fallback force sensors (load cell + HX711, FSR), including rig design, data pipeline, classifier and a 3-day build plan.
---

# Bread QA with tactile sensors (PaXini or fallback)

Goal: a rig that presses a bread sample in a controlled way, records force vs. displacement (and with PaXini, the
taxel pressure map + shear), pulls out texture features, and outputs PASS / FAIL (or fresh / stale / under- / over-proofed).
Facts below were checked against the linked sources (Dec 2026). "UNKNOWN" means no source confirmed it, so ask the vendor or test it.

## 1. PaXini hardware facts

### PX-6AX GEN3 (the one with a working SDK, so use this for a fast build)
- Hall-effect multidimensional tactile sensor. Outputs: 3-axis force array (per-taxel Fx/Fy/Fz), 3-axis resultant force, 3-axis resultant torque. [paxini.com/en/ax/gen3]
- Range: normal Fz 0–25 N, tangential ±10 N. Safe overload 200%, shock 300%. 3–5 V supply, 0–50 °C, IP68. [gen3 page, user manual]
- **Marketing vs. manual (important):** the web page says 1 MHz internal sampling, max output 1000 Hz, 0.01 N minimum force, 0.1 mm spatial resolution, <0.5% FS repeatability.
  The **GEN3 user manual** lists, for every model, **output 83.3 Hz, minimum detectable force 0.1 N, 1% FS accuracy, 1 mm spatial resolution**. The register protocol
  reports forces as **int8/uint8 counts at 0.1 N/LSB** (Fx, Fy −128…127; Fz 0…255, so 25.5 N max). Plan around **0.1 N steps at about 83–176 Hz**.
- 12 models (part code → taxel count): MC-M2020-Elite palm 20×20 mm (9), IP-S1610-Elite pad (25), DP-S1813-Elite tip (31), DP-S1813-Core (51),
  DP-S2015-Elite tip 20×15 mm (52), IP-M2324-Core pad 23×24 mm (68), CP-M3025-Core curved pad (77), DP-S3013-Core tip+pad (96), DP-S2716-Core (116),
  DP-M2826-Omega 28×26 mm (127), DP-L3530-Omega 35×30 mm (135), CP-L5325-Omega pad 53×25 mm (239). For bread, choose the **largest flat-ish face**
  (IP-M2324-Core, CP-M3025-Core or DP-L3530-Omega) so the contact area resembles a texture-analyser probe.
- Sensors do NOT plug into USB directly. You need a comm board:
  - **Single-Channel Serial Converter Board**: 1 sensor, UART→USB (CH340), request/response, about 176 Hz round trip. ¥50 at the PaXini mall, $56 at Robotopian. Works with GEN3 and GEN4.
  - **High-Speed Communication Board** (PXSR-STDOTO4B): up to 28 modules, auto-push about 91 Hz, auto-detects the model. $169 at Robotopian.
  - 10-channel SPI hub (no community driver yet).
- Raw sensor interfaces: SPI, I2C, UART (UART 921600 baud). Frames: header `55 AA`, little-endian length, device address (= module no. + 1), function `0xFB` read / `0x79` write, LRC.
  Registers: 1008–1010 resultant Fx/Fy/Fz, 1038+ per-taxel Fx,Fy,Fz (3 bytes each), config address 3 = re-zero ("calibrate") trigger. [GEN3 user manual]
- Software: the vendor ships a Windows host app (PXSR v1.0.7), C examples (UART/SPI/I2C), Python reference scripts (`USB_UI.py`, `Hand_UI.py`), protocol PDF v1.0.5,
  per-model taxel coordinate XLSX files and 3D models in the "product package". Get it from the seller or support@paxini.com. Windows only for the official app.
- **Community Python SDK** (MIT, beta, pip `paxini-sdk`, Win/macOS tested, needs only pyserial): https://github.com/Jingyi-Z/paxini-sdk
  ```python
  from paxini_sdk import SingleSensorBoard          # serial converter board
  with SingleSensorBoard("COM3", sensor="PXSR-STDDP03A") as b:   # MUST name the model
      b.calibrate()                                 # zero with nothing touching
      fx, fy, fz = b.read_resultant_force()         # counts; x0.1 = N
      pts = b.read_distributed_force()              # per-taxel
  ```
  `HighSpeedHandBoard("COM7").stream_auto_push(duration=…)` yields frames with `.resultant_forces_newtons` and `.distributed_forces_newtons`.
  CLI: `paxini list`, `paxini-smoke-serial --port COM3 --sensor PXSR-STDDP03A --calibrate`, `paxini-record --port … --out run.csv`.
  On Linux, assume the port is `/dev/ttyUSB0` (CH340); it should work via pyserial, but this is not verified.
- ROS 2: https://github.com/THU-DA-Robotics/paxini_ros2 (Humble, Tsinghua) · https://github.com/adnan-saood/paxini_ros2 (ros2_control). Skip ROS for a 3-day bench rig.

### PX-6AX GEN4 (newer)
- "6D" FUSE chip. Page claims 0.005 N, 1 MHz sampling, ≤1000 Hz output, 30 taxels/cm², 0–25 N normal (custom ≥300 N), ±10 N tangential, IP68, −10–50 °C, thickness down to 2 mm,
  "fully compatible with GEN3 lineup". The serial converter board is listed as GEN3+GEN4 compatible. **UNKNOWN:** whether paxini-sdk decodes GEN4 at better than 0.1 N, and the GEN4 price.

### Larger PaXini products (overkill for a 3-day bench QA)
- DexH13 hand: 4 fingers, 16 DoF (13 active), 1,140 tactile units / 3,420 channels, 8 MP palm camera, 15 N fingertip force, 5 kg payload, EtherCAT/Modbus.
  ¥98,000 at the PaXini mall (Robotopian lists it at $29,700). igus RBTX quotes about 3 weeks delivery.
- DexH5 hand $12,350, PX6D 6-axis F/T sensor $1,080 (Robotopian).

### Buying / lead time
- PaXini mall (China, CNY, Alipay/company transfer): GEN3 sensor ¥199, serial board ¥50. Overseas sales: sales_global@paxini.com. Support: support@paxini.com, +86 755 23574593.
- Robotopian (ships from Shenzhen): GEN3 sensor from $29, cable from $9, serial board $56, high-speed board $169. Typical delivery 9–15 business days, and made-to-order items take 10–30 days to dispatch.
- No Malaysia/Singapore distributor found. Authorized China distributor: Sekorm. **If the sensor isn't already in hand, it will not arrive within a 3-day window, so build on the fallback sensor and swap PaXini in later.**

## 2. What "touch" can measure on bread

| Metric | How to measure | Notes / reference values |
|---|---|---|
| **Crumb firmness** (main freshness KPI) | Force at fixed deformation. AACC 74-09: 25 mm slice (or 2×12.5 mm), 36 mm flat probe, 100 mm/min (≈1.7 mm/s), record force at 25% strain (6.25 mm). Test the slice centre, drop the end slices, and keep the crust on but avoid it. | White pan bread at 36 mm probe: about 2.0 N on day 1, 3.6 N on day 5 (Sehn & Steel), or 1.96 / 3.81 / 4.88 N on day 1/2/3 (Brookfield note). With a 20 mm plunger at 5 mm/s, fresh bread reads about 0.5–0.6 N (Sato 2016). |
| **Springiness / recovery** | TPA: two compressions (often 40–60% strain, 5 s rest). Springiness = recovered height on cycle 2 ÷ cycle 1 distance. | Drops as bread stales or with dense/under-proofed crumb. |
| **Cohesiveness** | Area under cycle-2 compression ÷ cycle-1 area. | Lower means crumbly or stale. |
| **Resilience** | Area under cycle-1 decompression ÷ cycle-1 compression area. | Instant elastic recovery. |
| **Hysteresis / energy loss** | Loading minus unloading area (1 − resilience). | Easy to compute from one cycle. |
| **Crust hardness / crispness** | Puncture with a small probe: about 3 mm at 2 mm/s for hardness (peak force), or about 2 mm at 0.5 mm/s for crispness (count fracture peaks, average force). | Needs a small stiff tip and more force. A PaXini pad is a poor puncture probe, so use the load cell + pin for crust. |
| **Proofing state** | Under-proofed means dense, tight crumb, higher firmness, less springy. Over-proofed means open and soft at first, but weak gluten leads to collapse, lower volume and irregular cells. | Combine firmness + springiness + loaf height/weight (density). |
| **Density** | Weight ÷ volume (calipers, or rapeseed/laser displacement). | Cheap, strong discriminator to add next to touch. |
| **Staling** | Firmness rises fast early: about 45% of a 12-day gain happens in the first 4 days. Maximum around day 4 at 5 °C. | Fridge storage speeds staling. Temperature-equilibrate samples to about 20–25 °C before testing. |

**Resolution check for PaXini:** fresh crumb under a 15–35 mm sensor face at 25% strain is only about **0.3–2 N, which is 3–20 counts at 0.1 N/LSB**. Fixes:
compress deeper (40–50%) or test the whole bun/loaf instead of a thin slice, use the largest sensor, average many presses, and
**put a 1 kg load cell in series as ground truth** (PaXini adds the pressure map, contact area and shear/slip, and the load cell gives fine normal force).

## 3. Rig designs (pick one that you can finish in about 6 hours)

1. **3D printer / CNC as a texture analyser (fastest, recommended):** mount the probe (PaXini sensor face down, or a 36 mm printed flat disc on a load cell) on the
   hotend/Z carriage. Drive Z over USB serial with G-code: `G91`, `G1 Z-6.25 F100` (= 1.7 mm/s, AACC), `G4 P5000` (5 s rest), `G1 Z6.25 F100`. The printer gives
   repeatable 0.01–0.04 mm positioning for free. Log the commanded Z position with each force sample.
2. **Stepper + T8 lead-screw stage:** NEMA17 + T8 (8 mm lead) + A4988/TMC2209 + Arduino. 200 steps/rev gives 0.04 mm per full step. Home with a limit switch.
3. **12 V linear actuator (Cytron about RM139 / 100 mm):** cheap and quick, but no position feedback. Add a potentiometer/encoder or time-based speed calibration. Least accurate.
4. **Gripper squeeze:** a servo parallel gripper with tactile pads on both jaws squeezes the whole bun to a fixed jaw closing. It looks great in a demo, but the servo
   position is coarse, so record the servo angle and calibrate it to mm with a caliper.

Fixture: flat rigid base plate with a printed bread-slice locator (centre the probe), a guide to cut 25 mm slices (or stack 2×12.5 mm), and a probe disc with a radiused edge.
Contact detection: start the stroke above the sample and define "touch" as force > trigger (for example 0.05 N on a load cell, or 2 counts on PaXini), then measure strain from that point.

**Calibration:**
- Zero (PaXini `calibrate()` / HX711 tare) with nothing touching, before every session. PaXini drifts with temperature.
- Dead weights: 50 / 100 / 200 / 500 g on the probe (0.49 / 0.98 / 1.96 / 4.9 N). Fit a linear scale factor and check that R² > 0.99.
- Reference foam: a block of fixed-density PU foam or a kitchen sponge as a "golden sample". Test it at the start and end of every session to catch drift.
- Displacement: check the commanded Z against calipers at 0, 5 and 10 mm.

## 4. Data pipeline (Python)

```
sensor stream ─► logger (CSV per press: t, z_mm, F_N, [taxels...]) ─► features ─► label ─► classifier ─► PASS/FAIL UI
```

```python
# features.py: one press = arrays t, z (mm, + = deeper), F (N); h0 = sample height (mm)
import numpy as np
trapz = getattr(np, "trapezoid", None) or np.trapz
def features(t, z, F, h0=25.0):
    i_touch = np.argmax(F > 0.05);  z = z - z[i_touch]
    i_peak  = int(np.argmax(F));    load, unload = slice(i_touch, i_peak+1), slice(i_peak, None)
    def F_at(strain): return float(np.interp(strain*h0, z[load], F[load]))
    k = np.polyfit(z[load][:max(5, (i_peak-i_touch)//3)], F[load][:max(5, (i_peak-i_touch)//3)], 1)[0]
    W_load = trapz(F[load], z[load]); W_unload = -trapz(F[unload], z[unload])
    return dict(F25=F_at(0.25), F40=F_at(0.40), Fpeak=float(F[i_peak]), stiffness=k,
                resilience=W_unload/W_load, hysteresis=1-W_unload/W_load,
                relax=float((F[i_peak]-F[unload][min(len(F[unload])-1, 50)])/F[i_peak]))
# TPA (two cycles): springiness = d2/d1, cohesiveness = W_load2/W_load1.
# PaXini extras per frame: contact_area = #taxels with Fz>0.1 N, centroid, pressure spread (std), shear |Fxy|/Fz.
```
- Reader adapters: `paxini_sdk` (above) · HX711 via an Arduino sketch printing `millis,grams` at 80 Hz (set the HX711 RATE pin high, since the default is 10 Hz) · FSR via ADC (qualitative only).
- Labels: use ground truth you can create on demand: **bread age** (day 0/1/2/3/5, same brand, sealed bag), **deliberate proofing faults** (bake under-, normal and over-proofed batches),
  or the commercial spec. Record brand, batch, age in hours, slice position, temperature and humidity in every row.
- Classifier ladder: (1) threshold on F25 (fresh < X N), using limits set from the mean ± 3σ of good samples. (2) `sklearn` LogisticRegression / RandomForest on
  [F25, F40, stiffness, resilience, springiness, contact_area]. Use group-k-fold **by loaf** (never put slices from one loaf in both train and test) and report a confusion matrix.
  With fewer than 100 presses, stay with thresholds or logistic regression.
- UI: Streamlit (`st.line_chart` of the live curve, a big green PASS / red FAIL, a feature table, and a "save as label X" button) or a Tkinter window. Store every run in a CSV/SQLite file.

## 5. Bill of materials (rough prices; MY = Malaysia retail)

| Item | Price | Note |
|---|---|---|
| PaXini PX-6AX GEN3 sensor (large pad/tip) | ¥199 (PaXini mall) / from $29 (Robotopian) | Lead time 9–30 days overseas |
| PaXini serial converter board (+ cable) | ¥50 / $56 (+ $9 cable) | Required |
| 1 kg load cell + HX711 | RM14.90 (Cytron MY) | **Buy today** as ground truth / fallback. A 5 kg version is RM15.90 |
| Arduino Uno/Nano (or ESP32) | about RM20–110 (local) | Reads the HX711 and drives the stepper |
| FSR402 | RM55 (Cytron MY) | Qualitative only: non-linear, drifts, about ±10–25% |
| NEMA17 + T8 lead-screw stage | about RM130–340 | Or reuse any 3D printer (RM0 if you already own one) |
| 12 V linear actuator 100 mm | RM139 (Cytron MY) | Simplest, but no position feedback |
| A4988/TMC2209 driver, limit switch, 12 V PSU | about RM30–60 | |
| 3D-printed probe disc (36 mm), fixture, slice guide | filament | |
| Calibration weights 50–500 g, caliper, bread knife/slicer | about RM40–80 | |

## 6. Pitfalls
- Crust or loaf edge under the probe skews firmness, so always test the slice centre and the same slice index from each loaf.
- Bread keeps staling and drying during the session. Bag samples and test within minutes of slicing. Never re-press the same spot (crumb is damaged after the first press).
- Speed changes force (viscoelastic), so keep speed constant and log it. Temperature changes crumb and Hall sensor zero, so re-zero and record the room temperature.
- PaXini: forces outside the sensing face, load on the housing, fast impacts, sharp objects and large uniform shear all give wrong resultants (manual FAQ). Mount by the connector
  boss only and keep magnets and steppers at least a few cm away (it claims stray-field immunity, but verify). Taxel counts saturate at 25.5 N.
- The Serial Converter Board can't identify the sensor model. Pass the right part code or the taxel decoding is garbage.
- An FSR is not a force sensor for QA numbers. A load cell needs a rigid mount and creeps under constant load, so tare before each press.
- Overfitting to one brand or day: hold out whole loaves or whole days.
- Food safety: cover the sensor face with food-safe film (and keep it the same film every time, because film changes the reading), and clean it per the manual (tape, lens cloth or mild alcohol on the elastomer only, never solvents on the housing).

## 7. Test protocol (minimum viable study)
1. Warm up the electronics for 10 min. Zero. Run the dead-weight check (4 weights × 3) and the foam golden sample (×5). Record CV, which should be < 5%.
2. Samples: 1 brand of white sandwich loaf, bought fresh. Store the loaves sealed at room temperature. Test at day 0, 1, 2, 3 (one fresh loaf per day if possible).
3. Per loaf: drop 3 end slices, take the 4 centre slices, 1 press each at the centre (or 3 spots ≥ 2 cm apart on a whole loaf). AACC single compression to 25% at 1.7 mm/s, plus a TPA (2×40%, 5 s rest) on a neighbouring slice.
4. Repeatability: gauge study where the same operator tests 10 slices of one loaf. Report the mean ± SD of F25 and aim for CV < 10%.
5. Acceptance demo: blind set of 10 samples (fresh vs ≥ 2-day). Target ≥ 90% correct, with a < 30 s cycle time per sample.

## 8. 3-day build plan (≈10 h/day)

**Day 1: rig + data (done = a clean force-vs-displacement curve saved to CSV)**
- 0–1 h: Order/collect parts. Confirm which PaXini model and board you have. Install `paxini-sdk` and the CH340 driver, and run `paxini-smoke-serial` (or HX711 tare).
- 1–4 h: Build the press (printer Z or a lead-screw stage) and print the probe disc + fixture. Mount the load cell in series under/over the PaXini face.
- 4–6 h: Logger script: move Z in steps or continuously, read force, write `t, z, F, taxels` CSV. Run the dead-weight calibration.
- 6–8 h: First presses on foam + bread. Check the curves look like crumb curves (rising, slope change, recovery).
- 8–10 h: Fix noise, triggering and sync. Done criteria: weight calibration R² > 0.99, foam CV < 5%, and 10 bread curves saved.

**Day 2: features + data collection (done = labeled dataset ≥ 80 presses + baseline classifier)**
- 0–2 h: `features.py` (F25, F40, peak, stiffness, resilience, springiness, PaXini contact area/shear). Plot by class.
- 2–7 h: Collect data: fresh vs aged (or buy day-old / reduced-price bread for "stale"), plus a deliberately under/over-proofed batch if baking. Get ≥ 20 presses per class.
- 7–9 h: Thresholds, then logistic regression / RandomForest with group-k-fold by loaf. Save the model (joblib).
- 9–10 h: Error review. Done criteria: classes separate on F25 with ≥ 85% CV accuracy.

**Day 3: product + demo (done = one-click PASS/FAIL in < 30 s, blind test passed)**
- 0–3 h: Streamlit UI: Start → press → live curve → features → PASS/FAIL + confidence → auto-log.
- 3–5 h: Automate the full cycle (home, press, retract) and add safety limits (max force 20 N for PaXini, max depth).
- 5–7 h: Blind test of 10–20 samples, then tune limits.
- 7–9 h: Write a 1-page spec (method, limits, accuracy, repeatability) and record a demo video.
- 9–10 h: Buffer for breakage.

## 9. Sources
- PaXini GEN3: https://paxini.com/en/ax/gen3 · GEN4: https://paxini.com/en/ax/gen4 · GEN2 (CN): https://paxini.com/cn/ax/gen2
- GEN3 user manual (CN PDF, specs/protocol): https://ae01.alicdn.com/kf/Sb3bb102e88c14079845f912544c3a4aeV.pdf
- GEN3 spec summary + boards: https://www.roboticscenter.ai/hardware/paxini-gen3/specs · https://robotopian.com/pages/guide/paxini-px-6ax
- Buy: https://mall.paxini.com/product/itpu/6894488c74e45ce616705b80 · https://mall.paxini.com/product/accessories/689ab6e4afa104b10a700c30 · https://robotopian.com/collections/paxini-robot
- DexH13: https://mall.paxini.com/product/dex/66f27ea530cd11a8e9d1d5ff · https://rbtx.igus.cn/zh-CN/components/end-effectors/paxini-dexterous-robotic-hand-dexh13-left-hand
- Python SDK: https://github.com/Jingyi-Z/paxini-sdk · https://pypi.org/project/paxini-sdk/ · ROS 2: https://github.com/THU-DA-Robotics/paxini_ros2 · https://github.com/adnan-saood/paxini_ros2
- AACC 74-09 / 74-10: https://www.cerealsgrains.org/resources/Methods/Pages/74StalenessTextrue.aspx · probe note: https://stablemicrosystems.com/products/probes/36mm-cylinder-probe-with-radius/
- Brookfield bread app note (values day 1–3): https://www.brookfieldengineering.com/-/media/ametekbrookfield/application-pdfs/texture-applications/food-texture/texture-app_bread-bakery.pdf
- Modified AACC (20 mm, 5 mm/s, staling max about day 4): https://www.jstage.jst.go.jp/article/fstr/22/4/22_443/_html/-char/en
- Staling values (Sehn & Steel summary): https://ovenlytic.com/store-baked-goods-tested/ · TPA on bread: https://pmc.ncbi.nlm.nih.gov/articles/PMC8194744/
- TPA definitions: https://www.stablemicrosystems.com/texture-analysis/texture-profile-analysis/ · crust puncture: https://doi.org/10.1111/j.1745-4603.2012.00368.x
- Proofing faults: https://www.ireks-kompendium.com/en/dough-technology/fermentation-process/faults-in-baked-goods-due-to-underproof-and-overproof
- Malaysia parts: https://my.cytron.io/p-1kg-load-cell-with-hx711-amplifier · https://my.cytron.io/c-linear-motor · https://my.cytron.io/p-force-sensitive-resistor-0.5-inches
