---
name: paxini-grip-verify
description: >-
  Engineering workflow, Rerun-only visualization policy, GEN4 hardware bring-up,
  and automated verification/linter checklist for the paxini-grip crusty bread QA repo.
  Use before committing, after editing paxini_grip/ or scripts/, or when troubleshooting
  Paxini GEN4 / Rerun / Arduino Uno hardware.
---

# Paxini-Grip Verification & Engineering Workflow

## 1. Ironclad Repo Policies
1. **100% Rerun visualization only**:
   - Every live view, 3D fingertip dome, force chart, and Factory Batch QA verdict lives in `paxini_grip/rerun_ui.py` (`paxini-grip viewer`).
   - Never add Streamlit, Gradio, Dash, Plotly, Matplotlib (inside `paxini_grip/`), FastAPI/Flask UIs, WebGL/Three.js viewers, or Tkinter/Qt GUIs.
2. **No mock mode in the Rerun viewer**:
   - `paxini_grip/rerun_ui.py` and `paxini-grip viewer` must only talk to real hardware. Never re-introduce `--mock` or `run_mock`.
3. **Loading-phase crackle detection only**:
   - Crust micro-fracture drops (`count_drops`) must only be evaluated on the loading segment (`0..peak`) so release ramps never create false crackle counts.

## 2. Automated Verification Linter & Checker
Run the full repository verification gate before completing any task or commit:

```bash
.venv/bin/python scripts/verify_repo.py
```

Fast lint-only pass (also installed as `.git/hooks/pre-commit`):

```bash
.venv/bin/python scripts/verify_repo.py --skip-pytest
```

### What `scripts/verify_repo.py` enforces
1. **Rerun-only AST import audit** across `paxini_grip/`, `scripts/`, and `tests/` (blocks `streamlit`, `gradio`, `dash`, `plotly`, `bokeh`, `panel`, `fastapi`, `flask`, `uvicorn`, `tkinter`, `PyQt*`, `PySide*`, `pyvista`, `open3d`, `vispy`, `nicegui`, `reflex`, and `matplotlib` inside `paxini_grip/`).
2. **No WebGL / JS viewer creep** inside `paxini_grip/` or `scripts/`.
3. **No `*dashboard*.py` files** in `paxini_grip/` or `tests/`.
4. **No mock viewer regression** (`run_mock` / `--mock` forbidden in `paxini_grip/rerun_ui.py` and `cli.py`'s `viewer` subcommand).
5. **`pyproject.toml` dependency audit** (bans non-Rerun UI deps; verifies `rerun-sdk` is declared).
6. **Python syntax compilation (`py_compile`)** on all `.py` files.
7. **CLI `--help` validation** (`paxini-grip --help` and `paxini-grip viewer --help`) to catch Python 3.14 `argparse` `%` formatting errors.
8. **Full `pytest` suite** (including `tests/test_repo_policy.py`).

## 3. Verified Hardware Quick Reference
- **Paxini GEN4 Board 1**: `Paxini__Adapter` (`28E9:018A`, `ADAPTER_FW02.40`), macOS `/dev/cu.usbmodem*`, 921600 baud, ~91 Hz auto-push, 2 active tips (`Ring-Tip`, `Little-Tip`) × 85 taxels.
  - Smoke test: `paxini-smoke --port /dev/cu.usbmodem* --calibrate --duration 5`
  - Live Rerun QA viewer: `paxini-grip viewer --calibrate`
  - Bench check (noise / weight / bread): `python scripts/bench_check.py --calibrate`
  - If `buffered 0 bytes` timeout occurs: unplug & replug the Paxini USB cable for 2 seconds to power-cycle the MCU. Never use 5A e-marked PD charging-only cables.
- **Arduino Uno + CNC Shield V3**:
  - X-axis slot A4988 (`STEP=D2, DIR=D5, EN=D8`), MS1+MS2 jumpers ONLY (1/8 = 200 steps/mm), `Vref ≈ 0.8 V`, 12 V 6 A PSU (verify Red `+` / Black `−`).
  - Flash: `cd firmware && pio run -e uno -t upload`
