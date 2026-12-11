# Paxini-Grip Repository Rules

These rules apply unconditionally to every code edit, script, skill, and review in this repository.

## 1. Rerun-ONLY Visualization (Non-Negotiable)
- **ALL visualization, live 3D surfaces, force plots, and QA UI MUST be built 100% with `rerun-sdk` (`paxini_grip/rerun_ui.py`, CLI `paxini-grip viewer`).**
- **NEVER** add, import, recommend, or depend on any alternative visualization or web UI framework:
  - Banned Python UI/viz frameworks: `streamlit`, `gradio`, `dash`, `panel`, `bokeh`, `plotly`, `altair`, `flask`, `fastapi`, `uvicorn`, `tornado`, `aiohttp`, `tkinter`, `PyQt5`, `PyQt6`, `PySide6`, `wx`, `pyvista`, `open3d`, `vispy`, `nicegui`, `reflex`, and `matplotlib` inside `paxini_grip/`.
  - Banned WebGL / JS viewers in runtime code: `three.js`, `babylon.js`, `webgl`, `chart.js`, `d3`, or custom browser-based live dashboards.
- Do not create `*dashboard*.py` files. All live UI changes go into `paxini_grip/rerun_ui.py` using `rerun` and `rerun.blueprint`.

## 2. Real Hardware Only in Viewer & Demos (No Mock Viewer)
- **NEVER** add `--mock`, `run_mock`, or synthetic demo generators to `paxini_grip/rerun_ui.py` or `paxini-grip viewer`.
- Target hardware (verified 11 Dec 2026):
  - **Paxini GEN4 High-Speed Communication Board**: `Paxini__Adapter` (USB CDC-ACM `28E9:018A`), firmware `ADAPTER_FW02.40`, macOS port `/dev/cu.usbmodem*`, 921600 baud, ~91 Hz auto-push, 2 active fingertips (`Ring-Tip`, `Little-Tip`) × **85 distributed taxels** each, driven via `paxini-sdk` (`HighSpeedHandBoard`).
  - **USB-C cable rule**: Never use 5A e-marked PD charging-only cables (e.g. Hynetek `0x2E99`); use a verified USB data cable.
  - **Press rig motion controller**: Arduino Uno R3 + CNC Shield V3 (X-axis slot, `STEP=D2, DIR=D5, EN=D8`, MS1+MS2 jumpers = 1/8 microstepping = 200 steps/mm) + A4988 (`Vref ≈ 0.8 V`) + 12 V 6 A PSU, flashed via `cd firmware && pio run -e uno -t upload`.

## 3. Industrial Bread QA Focus
- Target product is **crusty artisan bread / baguette / bánh mì QA** for commercial manufacturers and industrial judges.
- Every QA metric and Rerun panel must highlight **capabilities unique to an 85-taxel 3-axis array** (impossible with a camera or $5 single-axis load cell):
  - 91 Hz loading-phase crust micro-fracture drops (`count_drops` strictly on `0..argmax(fz)` — never on the unloading ramp)
  - 3-axis tangential shear (`Fxy`)
  - Contact Area (`mm²`), Peak Pressure (`kPa`), and Center of Pressure (`CoP`)
  - L/R fingertip imbalance / cavity CV across the 2 × 85 = 170 taxels
  - Actionable 4-class factory verdicts (`PASS`, `REJECT`, `ALERT`, `WARN`) + live Batch Yield %.

## 4. Mandatory Verification Gate
Before finishing any code change or commit, run:
```bash
.venv/bin/python scripts/verify_repo.py
```
This runs the Rerun-only policy linter, dependency check, Python syntax/AST check, CLI `--help` smoke check, and `pytest`.
