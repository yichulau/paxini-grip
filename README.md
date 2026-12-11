# paxini-grip — Tactile Bread QA with PaXini Sensors

> **Final design (9 Dec 2026):** [docs/final_design.md](docs/final_design.md) · [hardware/shopping_list_final.md](hardware/shopping_list_final.md) · the evidence comes from a seeded **simulation** (not hardware) comparing designs: [experiments/design_comparison/](experiments/design_comparison/README.md)

Hackathon workspace and resource pack for building a **non-destructive Bread Quality Assurance (QA) tactile sensing system** powered by **PaXini PX-6AX GEN3** multidimensional tactile sensors.

## Why Tactile QA for Bread?

Vision alone cannot tell whether a golden-brown loaf is fresh and springy, 2 days stale, underbaked and soggy inside, or has hollow crumb pockets. A **PaXini 3-axis distributed tactile sensor** (0.01 N sensitivity per vendor spec, reported at 0.1 N per count over the comm boards; triaxial `Fx/Fy/Fz` resultant + 9–239 distributed taxels) measures what a baker's fingers actually feel:

- **Firmness / Hardness** — peak normal force and compression slope during a gentle, non-destructive squeeze.
- **Springiness & Resilience** — elastic energy recovery on unload and rebound on a second tap.
- **Viscoelastic Relaxation** — force decay during a brief 1–2 s hold (separates springy fresh crumb from dense/soggy dough or brittle stale crumb).
- **Crust Crispness & Surface Friction** — high-frequency normal/shear micro-signatures and tangential friction ratio ($\mu = F_t / F_z$).
- **Spatial Crumb Uniformity** — per-taxel pressure distribution to spot hollow pockets, dense streaks, or uneven baking without slicing the loaf.

## Repository Layout

```text
paxini-grip/
├── pyproject.toml                           # Installable package (`pip install -e ".[dev]"`)
├── paxini_grip/                             # One package, two layers
│   ├── protocol.py                          # [SDK] Byte-exact GEN3 wire codec (LRC, High-Speed AA56 auto-push, fin_master)
│   ├── transport.py                         # [SDK] Length-aware pyserial 921600 8N1 + InMemoryTransport
│   ├── boards.py                            # [SDK] HighSpeedBoard, SerialBoard, MockBreadBoard
│   ├── tare.py                              # [SDK] Rolling thermal-drift software zero-tare
│   ├── registry.py                          # [SDK] All 12 PaXini PX-6AX GEN3 SKUs & point counts
│   ├── recorder.py                          # [SDK] Multi-finger CSV recorder & vendor pxsr-gen3 CSV replayer
│   ├── sensor.py                            # [rig] 3-fingertip reader: in-house SDK *or* paxini-sdk backend, + mock
│   ├── rig.py                               # [rig] Press-rig serial control (SerialRig), MockRig, fake firmware
│   ├── bread_model.py                       # [rig] Bread/dough simulator behind the mock sensor
│   ├── session.py, sync.py, logging_io.py   # [rig] Surface finding, force↔depth sync, CSV/Parquet + metadata
│   ├── qa_protocols.py, features.py         # [rig] Six press tests and their feature extractors
│   ├── ml.py                                # [rig] RandomForest: fresh/day-old/stale + 1–5 firmness grade
│   ├── rerun_ui.py                          # [viz] 100% Rerun 2-finger 3D tactile & Factory QA viewer
│   └── cli.py                               # `paxini-grip` CLI (SDK: list/sensors/smoke/record; rig: run/panel/train/…)
├── firmware/                                # PlatformIO press-rig firmware (ESP32 default, Arduino Uno), PROTOCOL.md
├── hardware/                                # Pin map, wiring (Mermaid + SVG/PNG), BOM (Taobao), mechanics, OpenSCAD probe head
├── docs/                                    # Press test protocols, baker data-collection guide + CSV template, Dec 20 runbook
├── data/mock/                               # Simulated training set for the baseline model
├── tests/
│   ├── test_sdk.py                          # Offline byte-exact wire protocol & mock-board tests
│   └── test_*.py                            # Press-rig suite (mock mode) + SDK cross-check (in-house vs paxini-sdk)
└── resources/
    ├── README.md                            # Hackathon roadmap & quickstart index
    ├── 01_paxini_hardware_and_protocol.md   # GEN3 variants, comm boards, wire protocol, setup & gotchas
    ├── 02_sdk_and_ecosystem_links.md        # Open-source SDKs, ROS2, LeRobot, datasets & papers
    ├── 03_bread_qa_science_and_metrics.md   # Bakery TPA science, feature math & grading rubric
    ├── 04_system_architecture_and_pipeline.md # Hardware rigs, software pipeline & data schemas
    ├── 05_hackathon_demo_and_pitch_guide.md # Physical bread samples, live demo script & judge Q&A
    ├── 06_industrial_bakery_qa_optical_vs_tactile.md # Factory deployment: optical vs tactile, HACCP, SPC & PLC
    ├── 07_transcript_deep_analysis_and_dec20_plan.md # PaXini tutorial analysis, SKU order & Dec 20 / CES plan
    ├── 08_paxini_sensor_selection_and_bom.md # Sensor SKU comparison, comm boards, cables BOM & YH order template
    ├── 09_grokbot_3day_build_playbook.md    # 3-day build plan (+ 09a summary)
    ├── sensor_registry.json                 # All 12 PaXini PX-6AX GEN3 variants & point counts
    └── scripts/
        ├── requirements.txt                 # Python dependencies
        ├── bread_qa_profiles.json           # Tunable QA thresholds per bread style
        ├── paxini_bread_qa.py               # Runnable QA engine wired to paxini_grip SDK
        └── test_bread_qa.py                 # Bread QA offline verification suite
```

## Quick Start — Our In-House `paxini_grip` SDK

```bash
# Install our standalone PaXini GEN3 SDK in editable mode
pip install -e ".[dev]"

# Run all tests: SDK wire protocol, Bread QA engine, press-rig suite (no hardware needed)
pytest -v

# CLI tools
paxini-grip sensors                                    # list all 12 GEN3 SKUs
paxini-grip list                                       # detect USB-serial ports
paxini-grip smoke --board mock --max-frames 40         # test dual-finger stream offline
paxini-grip smoke --board high-speed --port /dev/ttyUSB0 --calibrate --auto-tare
paxini-grip record --board high-speed --port /dev/ttyUSB0 --calibrate --out bread_run.csv
```

### Python API (Dual-Finger High-Speed Board)

```python
from paxini_grip import HighSpeedBoard

with HighSpeedBoard("/dev/ttyUSB0", auto_track_tare=True) as board:
    print("Firmware:", board.read_version())
    board.calibrate()
    for frame in board.stream(duration_s=10.0):
        for name, mod in frame.modules.items():
            print(name, mod.fx, mod.fy, mod.fz, mod.distributed.shape)
```

### Run the Bread QA Engine

```bash
# Zero-hardware demo across 6 bread conditions (fresh, day-old, stale, soggy, brittle, hollow)
python3 resources/scripts/paxini_bread_qa.py --mode sim --demo-all

# Live PaXini High-Speed Board (auto-detects GEN3 sensor variant)
python3 resources/scripts/paxini_bread_qa.py --mode high-speed --port /dev/ttyUSB0 --calibrate --bread-type soft_bun

# Live PaXini Single-Channel Serial Converter Board
python3 resources/scripts/paxini_bread_qa.py --mode serial --port /dev/ttyUSB0 --sensor PXSR-STDDP03G --calibrate --bread-type white_loaf
```


## Press-Rig Demo (Dec 20): Three Fingertips on a Motorised Press

The rig puts **three DP-S2015-Elite fingertips** (52 taxels each) on a NEMA17 + T8 lead-screw press. The press controls depth, speed and hold, so a single sensor head runs six repeatable tests. It then predicts **fresh / day-old / stale** and a **1–5 firmness grade**.

```
 PC (paxini-grip) ──USB 921600── PXSR-STDOTO4B ── 3 × DP-S2015-Elite fingertips
        │                                                ▲ pressed into bread by
        └────USB 115200── ESP32 + TMC2209 ── NEMA17 + T8 lead-screw press
```

| Method | What it measures | Limits |
|---|---|---|
| Lab texture analyser (TA.XT, AACC 74-09) | Force vs. compression, gold standard | Expensive benchtop unit, destructive, needs an operator |
| Cameras / optical crumb scanners | Colour, cell size, shape | **Can't feel** firmness, staling or spring-back |
| Acoustic / impact | Crust crackle, resonance | Laser vibrometers, noisy environments, little crumb information |
| **Tactile fingertips on a press (this repo)** | Force **and** a 52-point pressure map at 3 spots | Small contact area, so lower force. Mounts on a gripper |

| Test | Command | Key outputs |
|---|---|---|
| Firmness (AACC 74-09 style, force at 25 % strain) | `paxini-grip run firmness` | `firm_f25`, modulus |
| TPA double press | `paxini-grip run tpa` | hardness, springiness, cohesiveness, chewiness, resilience |
| Stress relaxation | `paxini-grip run relaxation` | % decay, time constant |
| Crumb uniformity (3 spots + taxel map) | `paxini-grip run uniformity` | across-fingertip CV, taxel spread |
| Crust crispness | `paxini-grip run crust --side crust` | force-drop count |
| Dough poke | `paxini-grip run poke --product dough` | spring-back → proof call |

Full details are in [docs/test_protocols.md](docs/test_protocols.md). The demo plan is in [docs/demo_runbook.md](docs/demo_runbook.md), and the guide for bakers in VN/ID is [docs/data_collection_guide.md](docs/data_collection_guide.md).

### Quick start (mock mode, no hardware)
```bash
pip install -e ".[dev]"
paxini-grip demo                                   # simulate dataset -> train -> grade 3 unseen loaves
paxini-grip run tpa --mock --age-h 30 --sample-id L1
paxini-grip mock-dataset --n 300 && paxini-grip train
paxini-grip panel --mock --age-h 70 --rating 4     # TPA + relaxation + prediction
paxini-grip viewer --mock --sensor-gen 4           # 100% Rerun 2-finger 3D tactile + Factory QA demo
```

![Mock TPA curves and taxel map](docs/img/mock_curves.png)

*Mock output (`python scripts/plot_mock_examples.py`). The simulator in `paxini_grip/bread_model.py` is illustrative only, so retrain on real presses.*

### Hardware setup
1. Build the rig: [hardware/mechanical.md](hardware/mechanical.md), [hardware/bom.md](hardware/bom.md), [hardware/pinmap.md](hardware/pinmap.md), [hardware/wiring.svg](hardware/wiring.svg).
2. Flash the firmware: `cd firmware && pio run -e esp32dev -t upload`. Then `pio device monitor -b 115200` and type `HOME`. The protocol is in [firmware/PROTOCOL.md](firmware/PROTOCOL.md).
3. Check the sensors: `paxini-grip list`, then `paxini-grip smoke --board high-speed --port <PXB> --calibrate`.
4. Run a test:
   ```bash
   paxini-grip run firmness --rig-port /dev/ttyUSB0 --sensor-port /dev/ttyUSB1 \
       --modules Thumb-Tip,Index-Tip,Middle-Tip --sensor-backend auto \
       --sample-id VN-001 --bread-type banh_mi --age-h 6 --rating 2
   ```
   `--sensor-backend inhouse` uses this repo's `HighSpeedBoard`. `--sensor-backend paxini-sdk` uses the community [paxini-sdk](https://github.com/Jingyi-Z/paxini-sdk) (MIT, `pip install -e ".[paxini-sdk]"`). `auto` picks paxini-sdk when installed, because it's been verified on PXSR-STDOTO4B + DP-S2015-Elite hardware by its author, and falls back to the in-house SDK. Both decode identical bytes; this is checked in `tests/test_sdk_adapter.py`.

### Assumptions to confirm
* **Module names:** they depend on which board slots the 3 fingertips use. Pass `--modules` in left/centre/right order.
* **Board power:** the PXSR-STDOTO4B is assumed USB-powered.
* **Probe mount:** the fingertip body size in `hardware/sensor_mount.scad` is a guess. Measure it first.
* **Sensitivity:** Fz is a uint8 at 0.1 N per count, so it saturates at 25.5 N. Soft fresh bread may only give about 0.5–1 N per fingertip. See the mitigations in docs/test_protocols.md.
* **Baker rating:** defined as a hand-feel **firmness** grade from 1 (very soft) to 5 (very firm).

See [resources/README.md](resources/README.md) for the complete hackathon playbook.

## Full design & shopping list

Complete mechanical/electrical design for the 3-fingertip GEN4 press, with assembly
drawings and a Taobao shopping list (≈ ¥320–580 excl. Paxini parts):
[hardware/shopping_list.md](hardware/shopping_list.md) · [hardware/mechanical.md](hardware/mechanical.md) ·
[hardware/img/](hardware/img/). **No robot arm required** — see [docs/why_not_a_robot_arm.md](docs/why_not_a_robot_arm.md) (SO-ARM101 costs ~3–7× this whole station).

## GEN4 sensors (experimental) — `feat/gen4-support`

The hardware we received is **PX6AX GEN4**. GEN3 remains the verified path; GEN4 is wired in behind a switch and a
protocol-identification tool, because Paxini has not published the GEN4 USB/UART protocol.

```bash
paxini-grip sensors --sensor-gen 4                      # 19 GEN4 models (taxel counts known for 2)
paxini-grip sniff --port /dev/ttyUSB0                   # DAY ONE: try 14 bauds, log raw bytes, run all frame parsers
paxini-grip sniff --fake                                # dry run against a simulated GEN4 device
paxini-grip smoke --board serial --sensor-gen 4 --port /dev/ttyUSB0 --baud 921600
paxini-grip run tpa --mock --sensor-gen 4               # full mock pipeline with 85-taxel fingertips
paxini-grip viewer --mock --sensor-gen 4
```

Read [`docs/gen4_notes.md`](docs/gen4_notes.md): what is confirmed (85 taxels, resultant register 20050, SPI framing — from a
third party with real GEN4 sensors), what is guessed (UART framing/baud, taxel scale) and the day-one checklist.

## Licence
MIT. See [LICENSE](LICENSE).


## Six tips, three boards, plus a camera (`feat/six-tip-vision`)
Paxini supplied **3 GEN4 boards × 2 fingertips**:
- **board 1 (press):** firmness, TPA, stickiness and evenness on the Z head
- **board 2 (gripper):** squeeze test on a servo pinch gripper (`GRIP`/`GHOLD`/`RELEASE`)
- **board 2 (secondary demo, wearable glove):** `paxini-grip glove`, `scripts/glove_demo.py`, [docs/glove_design.md](docs/glove_design.md), [hardware/glove_parts.md](hardware/glove_parts.md). A simulation says it is about 70 % accurate against the rig's 98 % (91 % for fresh vs stale), so it's a demo extra and not an instrument: [experiments/glove_vs_rig/](experiments/glove_vs_rig/README.md)
- **board 3 (handheld):** baker probe for field data in Vietnam and Indonesia (`paxini-grip handheld`)

A 1080p USB camera with an LED ring adds crust colour, crumb cells and size/shape (`paxini_grip/vision.py`), fused with touch in `paxini_grip/fusion.py`.

- Why the design is built this way, and how each test works: [`docs/design_rationale.md`](docs/design_rationale.md)
- Figures: `hardware/img/` (regenerate with `python scripts/make_design_figures.py`)
- Printed parts: `hardware/sensor_mount.scad` (2-tip head), `hardware/gripper_finger.scad`, `hardware/handheld_probe.scad`
