# paxini-grip: tactile bread QA with Paxini fingertips

**Bakers judge bread by pressing it. Cameras can't feel.** paxini-grip puts three Paxini GEN3 tactile fingertips on a small motorised press. It measures what a baker's finger measures (firmness, spring-back, crumb evenness, crust crackle and dough proof) as repeatable numbers, then predicts **fresh / day-old / stale** and a **1–5 firmness grade**.

Built for the Paxini tactile-sensor competition (demo day **20 Dec 2026**).

```
 PC (paxini-grip host) ──USB 921600── Paxini PXSR-STDOTO4B ── 3 × DP-S2015-Elite fingertips (52 taxels each)
        │                                                              ▲ pressed into bread by
        └────────USB 115200── ESP32 + TMC2209 ── NEMA17 + T8 lead-screw press (depth, speed, hold)
```

## Why tactile? (the pitch)
| Method | What it measures | Limits |
|---|---|---|
| Lab texture analyser (TA.XT, AACC 74-09) | Force vs. compression, gold standard | Expensive benchtop unit, destructive, needs an operator. Not for the line or the shop |
| Cameras / optical crumb scanners | Colour, cell size, shape | **Can't feel** firmness, staling or spring-back |
| Acoustic / impact | Crust crackle, resonance | Laser vibrometers, noisy environments, little crumb information |
| **Tactile fingertip (this project)** | Force **and** a 52-point pressure map, 3 spots at once | Small contact area, so lower force (see risks). It mounts on a robot hand or gripper |

* The same sensor runs **six tests** (firmness, TPA, stress relaxation, crumb uniformity, crust crispness and dough poke), just by changing the press program.
* Its metrics map onto established food-science tests: AACC 74-09 firmness and Texture Profile Analysis. Judges can compare them with what they already know.
* It digitises the baker's own judgement: the poke test and the squeeze test. The labels come from **real bakers in Vietnam and Indonesia** (see [data collection guide](docs/data_collection_guide.md)).
* The path to product: the same fingertips on a gripper can grade bread while handling it.

## Repository layout
```
firmware/   PlatformIO press-rig firmware (ESP32 default, Arduino Uno), PROTOCOL.md
hardware/   pin map, wiring (Mermaid + SVG/PNG), BOM (Taobao), mechanical notes, OpenSCAD probe head
host/       Python package `paxini_grip` (sensor reader, rig control, protocols, features, ML, dashboard, CLI)
tests/      pytest suite, fully in mock mode
docs/       test protocols, baker data-collection guide + CSV template, Dec 20 demo runbook
data/mock/  simulated training set used by the baseline model
```

## Quick start (mock mode, no hardware)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # paxini-sdk, numpy, pandas, scikit-learn, streamlit, pyarrow, pytest
pytest -q                        # all tests run against the simulator

paxini-grip demo                 # simulate dataset -> train -> grade 3 unseen loaves
paxini-grip run tpa --mock --age-h 30 --sample-id L1      # one test, saved to data/sessions/
paxini-grip mock-dataset --n 300                           # -> data/mock/mock_features.csv
paxini-grip train                                          # -> models/baseline.joblib
paxini-grip panel --mock --age-h 70 --rating 4             # TPA + relaxation + prediction
paxini-grip dashboard --mock                               # http://localhost:8501
```
Other commands: `paxini-grip features <recording.csv>`, `paxini-grip predict --recordings tpa.csv relax.csv`, `paxini-grip rig --fake HOME "TPA 5 2 1"`, `paxini-grip ports`.

The mock sensor runs a simple bread simulator (`host/paxini_grip/bread_model.py`). It uses power-law crumb elasticity, viscoelastic relaxation, time-dependent spring-back, second-cycle softening, crust fractures and dough proofing. It's followed by the real sensor's limits: 0.1 N quantisation, uint8 Fz, about 80 Hz with jitter, and 52 taxels. Its numbers are **illustrative**. Retrain on real data before you claim anything.

![Mock TPA curves and taxel map](docs/img/mock_curves.png)

*Mock output (`python scripts/plot_mock_examples.py`): TPA curves for fresh, day-old and stale bread, and one fingertip's 52-taxel map.*

## Hardware setup
1. **Build the rig.** See [hardware/mechanical.md](hardware/mechanical.md), [hardware/bom.md](hardware/bom.md) and [hardware/pinmap.md](hardware/pinmap.md). The wiring diagram is in [hardware/wiring.svg](hardware/wiring.svg).
2. **Flash the firmware:** `cd firmware && pio run -e esp32dev -t upload`, then `pio device monitor -b 115200` and type `HOME`.
3. **Connect the Paxini board** (PXSR-STDOTO4B) and the 3 fingertips. Run `paxini-grip ports` to see both serial ports. Then run `paxini-smoke --port <PORT> --calibrate`, the paxini-sdk console script, to confirm the sensors stream.
4. **Run a test:**
   ```bash
   paxini-grip run firmness --rig-port /dev/ttyUSB0 --sensor-port /dev/ttyUSB1 \
       --modules Thumb-Tip,Index-Tip,Middle-Tip --sample-id VN-001 --bread-type banh_mi --age-h 6 --rating 2
   ```
   The probe homes, finds the bread surface by stepping down until a fingertip reads ≥ 0.1 N, parks 2 mm above it, then runs the protocol. Sensors are zeroed (`calibrate()`) at start-up, **with the probe in free air**.
5. **Dashboard:** run `paxini-grip dashboard`, then pick *Hardware* and set the ports.

## How it works
* **Sensors.** `host/paxini_grip/sensor.py` uses the community [paxini-sdk](https://github.com/Jingyi-Z/paxini-sdk) (MIT): `HighSpeedHandBoard(port).calibrate()`, `read_auto_push_config()`, `stream_auto_push()`. Each `AutoPushFrame` gives `resultant_forces_newtons` and `distributed_forces_newtons` per module. They're read in a background thread and timestamped with `time.monotonic()`. A `SerialConverterReader` fallback polls `SingleSensorBoard`s.
* **Rig.** The firmware streams `P,<t_ms>,<pos_mm>,<phase>,<seg>` at 100 Hz. `SerialRig` maps firmware time to host time, and `sync.merge` interpolates depth at each sensor frame.
* **Storage.** Each test is saved as a CSV + Parquet, with metadata columns (sample, bread type, age, baker rating, notes…), plus a JSON sidecar and a running `features.csv`. The `panel` command appends one row per sample to `features_panel.csv`, which is the training table.
* **Features and ML.** `features.py` covers six extractors. `ml.py` uses RandomForest for the freshness class and the firmness grade, on 11 panel features.

## Assumptions to confirm (also marked `ASSUMPTION` in the code)
* **paxini-sdk:** coded against **v0.1.0** (verified on hardware by its author with the PXSR-STDOTO4B and the DP-S2015-Elite). Fz is one unsigned byte (0–25.5 N) and Fx/Fy are signed bytes, at 0.1 N per count. Per-taxel Fz uses the same scale.
* **Module slots:** the module names the 3 fingertips appear under depend on which board ports they're plugged into. Pass `--modules` in left/centre/right order.
* **PXSR-STDOTO4B power:** assumed to be USB-powered.
* **Fingertip body size** for the 3D-printed mount is a guess. Measure it first.
* **Sensitivity:** at 25 % strain on soft bread, a fingertip may see only 0.3–1 N, i.e. 3–10 counts. See [docs/test_protocols.md](docs/test_protocols.md#sensitivity-risk) for mitigations: deeper strain, stacking slices, a flat cap.
* **Baker rating** is defined as a hand-feel **firmness** grade from 1 (very soft) to 5 (very firm).

## Licence
MIT. See [LICENSE](LICENSE). paxini-sdk is MIT © its authors and is installed as a dependency, not vendored.
