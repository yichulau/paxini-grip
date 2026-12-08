# paxini-grip — Tactile Bread QA with PaXini Sensors

Hackathon workspace and resource pack for building a **non-destructive Bread Quality Assurance (QA) tactile sensing system** powered by **PaXini PX-6AX GEN3** multidimensional tactile sensors.

## Why Tactile QA for Bread?

Vision alone cannot tell whether a golden-brown loaf is fresh and springy, 2 days stale, underbaked and soggy inside, or has hollow crumb pockets. A **PaXini 3-axis distributed tactile sensor** (0.01 N sensitivity, triaxial `Fx/Fy/Fz` resultant + 9–239 distributed taxels) measures what a baker's fingers actually feel:

- **Firmness / Hardness** — peak normal force and compression slope during a gentle, non-destructive squeeze.
- **Springiness & Resilience** — elastic energy recovery on unload and rebound on a second tap.
- **Viscoelastic Relaxation** — force decay during a brief 1–2 s hold (separates springy fresh crumb from dense/soggy dough or brittle stale crumb).
- **Crust Crispness & Surface Friction** — high-frequency normal/shear micro-signatures and tangential friction ratio ($\mu = F_t / F_z$).
- **Spatial Crumb Uniformity** — per-taxel pressure distribution to spot hollow pockets, dense streaks, or uneven baking without slicing the loaf.

## Repository Layout

```text
paxini-grip/
├── README.md
└── resources/
    ├── README.md                              # Hackathon roadmap & quickstart index
    ├── 01_paxini_hardware_and_protocol.md     # GEN3 variants, comm boards, wire protocol, setup & gotchas
    ├── 02_sdk_and_ecosystem_links.md          # Open-source SDKs, ROS2, LeRobot, datasets & papers
    ├── 03_bread_qa_science_and_metrics.md     # Bakery TPA science, feature math & grading rubric
    ├── 04_system_architecture_and_pipeline.md # Hardware rigs, software pipeline & data schemas
    ├── 05_hackathon_demo_and_pitch_guide.md   # Physical bread samples, live demo script & judge Q&A
    ├── 06_industrial_bakery_qa_optical_vs_tactile.md # Factory deployment: optical vs tactile, HACCP, SPC & PLC
    ├── 07_transcript_deep_analysis_and_dec20_plan.md # PaXini tutorial analysis, SKU order & Dec 20 / CES plan
    ├── 08_paxini_sensor_selection_and_bom.md  # Sensor SKU comparison, comm boards, cables BOM & YH order template
    ├── sensor_registry.json                   # All 12 PaXini PX-6AX GEN3 variants & point counts
    └── scripts/
        ├── requirements.txt                   # Python dependencies
        ├── bread_qa_profiles.json             # Tunable QA thresholds per bread style
        ├── paxini_bread_qa.py                 # Runnable QA engine (PaXini SDK + CSV replay + physics sim)
        └── test_bread_qa.py                   # Offline verification suite
```

## Quick Start (Zero Hardware Needed to Start Coding)

```bash
cd resources/scripts
pip install -r requirements.txt

# Run simulated bread QA demo across 5 bread conditions (fresh, stale, soggy, overbaked, hollow)
python3 paxini_bread_qa.py --mode sim --demo-all

# Run offline tests
pytest -q
```

When your PaXini hardware is plugged in over USB:

```bash
# High-Speed Communication Board (auto-detects GEN3 sensor variant)
python3 paxini_bread_qa.py --mode high-speed --port /dev/ttyUSB0 --calibrate --bread-type soft_bun

# Single-Channel Serial Converter Board (specify sensor part code, e.g., PXSR-STDDP03G)
python3 paxini_bread_qa.py --mode serial --port /dev/ttyUSB0 --sensor PXSR-STDDP03G --calibrate --bread-type white_loaf
```

See [resources/README.md](resources/README.md) for the complete hackathon playbook.
