# PaXini Bread QA — Hackathon Resources Hub

Everything the team needs to go from unboxing a **PaXini tactile sensor** to demoing a live **Bread Quality Assurance (QA)** system at a hackathon.

## Contents

| File | What's Inside | When to Read |
| :--- | :--- | :--- |
| [01_paxini_hardware_and_protocol.md](01_paxini_hardware_and_protocol.md) | All 12 PX-6AX GEN3 sensor SKUs, High-Speed vs Serial Converter boards, byte-exact `921600` baud protocol, register map, calibration frame, OS setup, and known firmware/UI gotchas | **First (Hour 0–1)** — before plugging in hardware |
| [02_sdk_and_ecosystem_links.md](02_sdk_and_ecosystem_links.md) | Verified GitHub SDKs (`paxini-sdk`, `paxini_ros2`, `lerobot-paxini`, `px_omnisharing_dataprocess_kit`, `tlabel`), vendor docs, and food tactile QA research papers | **Hour 0–2** — choosing your stack |
| [03_bread_qa_science_and_metrics.md](03_bread_qa_science_and_metrics.md) | Bakery Texture Profile Analysis (TPA / AACC 74-09), non-destructive force limits, exact tactile feature equations, and 0–100 bread grading rubric | **Hour 1–3** — designing QA features & thresholds |
| [04_system_architecture_and_pipeline.md](04_system_architecture_and_pipeline.md) | 3 hardware rig options (handheld probe vs parallel gripper vs dexterous hand), real-time FSM + ML pipeline, and CSV/JSONL schemas | **Hour 2–4** — splitting team workstreams |
| [05_hackathon_demo_and_pitch_guide.md](05_hackathon_demo_and_pitch_guide.md) | How to stage 5 real bread samples for judges, 3-minute live demo choreography, backup replay strategy, and judge Q&A | **Final 3 hours** — demo prep & pitch |
| [06_industrial_bakery_qa_optical_vs_tactile.md](06_industrial_bakery_qa_optical_vs_tactile.md) | Factory-grade perspective: optical AOI vs PaXini tactile, 4 industrial deployment patterns (inspect-while-picking, post-bagging seal+freshness, at-line SPC cobot, vision-triggered Tier-2), hygiene/HACCP, thermal auto-tare & PLC/OPC-UA integration | **Pitch & Architecture** — answering tough industrial judge questions |
| [07_transcript_deep_analysis_and_dec20_plan.md](07_transcript_deep_analysis_and_dec20_plan.md) | Deep analysis of PaXini tutorial transcript: 80%–110% judging formula, urgent 1-hour SKU + comm board order spec, Vietnam shipping risk mitigation, Optical vs Acoustic vs Low-Mass Impact vs Tactile comparison, and 12-day Dec 20 / CES sprint plan | **Read Immediately** — executive strategy & hardware request |
| [08_paxini_sensor_selection_and_bom.md](08_paxini_sensor_selection_and_bom.md) | Head-to-head PaXini GEN3 sensor SKU evaluation (dimensions, taxels, human finger vs SO-101 jaw vs whole-loaf QA), mandatory comm boards & harnesses BOM, and ready-to-send EN/CN order message to `YH` | **Send Within 1 Hour** — hardware selection & BOM |
| [09_paxini_gen4_protocol_and_setup.md](09_paxini_gen4_protocol_and_setup.md) | **Official PX6AX GEN4** specs, all 18 models & taxel counts, `20050` (`0.05 N/LSB`) resultant register, `device_id=3` fingertip default, and GEN4 bring-up commands (with official PDFs in [manuals/](manuals/)) | **Start Here for GEN4 Hardware!** |
| [sensor_registry.json](sensor_registry.json) | Machine-readable lookup table of all 12 PaXini PX-6AX GEN3 sensor variants and distributed point counts | Reference for drivers & scripts |
| [scripts/paxini_bread_qa.py](scripts/paxini_bread_qa.py) | Ready-to-run Python QA engine supporting live PaXini hardware (`paxini-sdk`), CSV replay, and viscoelastic bread simulation | **Immediately** — run in `--mode sim` before hardware arrives |
| [scripts/bread_qa_profiles.json](scripts/bread_qa_profiles.json) | Configurable force/stiffness/resilience/uniformity profiles for 4 bread types | Tune on your actual hackathon bread samples |

---

## 24-Hour Hackathon Execution Plan

### Phase 0 — Hardware Bring-Up (Hours 0–2)
1. Identify your **sensor variant** (check part code on label or count distributed points) and **communication board** (High-Speed Board vs Serial Converter Board vs 10-Channel SPI Hub).
2. Install `paxini-sdk` (`pip install git+https://github.com/Jingyi-Z/paxini-sdk.git`) and verify live readings with `paxini-smoke` or `paxini-smoke-serial`.
3. **Avoid the v1.0.11 Windows app OTA hang** (documented in [01_paxini_hardware_and_protocol.md](01_paxini_hardware_and_protocol.md#known-gotchas--troubleshooting)) — prefer Python `paxini-sdk` directly or fallback to `pxsr-gen3` v1.0.7.
4. Mount the sensor cleanly on your test fixture (handheld probe, 2-finger parallel gripper, or robot arm jaw) and verify unloaded zero calibration.

### Phase 1 — Bread Sample Prep & Baseline Data Collection (Hours 2–6)
1. Acquire or prepare **4–5 distinct bread conditions** (same loaf brand/type if possible for clean comparison):
   - **Fresh Optimal** (freshly baked or newly opened soft loaf/bun)
   - **Stale / Firm** (air-exposed 12–48 h or lightly toasted/dried out)
   - **Underbaked / Soggy** (steamed or lightly dampened crumb — soft but zero springback)
   - **Overbaked / Hard Crust** (dry, high stiffness, crisp micro-fracture spikes)
   - **Defect / Hollow / Crushed** (internal cavity carved out from the bottom or pre-squished spot)
2. Record **10–15 gentle probe cycles per condition** (2-tap or squeeze–1s hold–release, capped at `< 3.5 N` for soft bread so you don't crush the sample!) into labeled CSVs.
3. Verify each condition separates cleanly on **Firmness ($F_{\text{peak}}$)**, **Resilience ($E_{\text{unload}}/E_{\text{load}}$)**, **Relaxation ratio**, and **Spatial Uniformity**.

### Phase 2 — QA Engine, Classifier & Live Dashboard (Hours 6–16)
1. Plug your real recorded CSVs into `scripts/paxini_bread_qa.py --mode csv` to calibrate `scripts/bread_qa_profiles.json`.
2. Train a lightweight supervised model (e.g., `RandomForestClassifier` or `MLP` on the extracted 12-feature tactile vector) alongside the interpretable physics rubric so judges see **both** explainable bakery metrics and ML confidence.
3. Build a clean live UI (Streamlit / FastAPI + WebSocket / Rerun 3D viewer) showing:
   - Real-time 3D distributed taxel heatmap (`Fz` + shear vectors `Fx, Fy`)
   - Live force-time compression & recovery curve
   - Instant **PASS / WARN / REJECT** badge + 0–100 Freshness/Quality score + defect diagnosis
   - Batch QA log (loaf counter, pass rate, shelf-life estimate)

### Phase 3 — Integration, Closed-Loop Gentle Grip & Polish (Hours 16–22)
1. If using a gripper/arm: close the force loop so the gripper stops compressing as soon as $F_z \ge F_{\text{target}}$ (non-destructive inspection) and sorts PASS vs REJECT loaves into separate bins.
2. Record 3 clean "golden" real-hardware CSV sessions as a **live-demo backup** in case of USB cable issues on stage.
3. Rehearse the 3-minute live demo using [05_hackathon_demo_and_pitch_guide.md](05_hackathon_demo_and_pitch_guide.md).
