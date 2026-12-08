# 04 — System Architecture, Hardware Rigs & Data Pipeline

Practical engineering blueprint to build and ship a working **PaXini Bread QA** system within hackathon time constraints.

---

## 1. Choose Your Hardware Rig (Pick Based on Available Hardware)

### Option A — Handheld / Benchtop Tactile QA Probe *(Fastest & Most Reliable Hackathon MVP)*
- **Hardware:** 1× PaXini PX-6AX GEN3 fingertip (`DP-S2015-Elite` or `DP-L3530-Omega`) or flat pad (`CP-M3025-Core`) mounted on a 3D-printed handle or simple vertical linear guide (even a manual drill-press stand / spring guide), connected via **High-Speed Board** or **Serial Converter Board** to a laptop over USB.
- **Why it wins hackathons:** Zero robot calibration failures during judging; you can let **judges hold the probe or watch you tap 5 real loaves** in 60 seconds while the dashboard grades every loaf live!
- **Tip:** Add a simple mechanical depth-stop collar (e.g. 6 mm travel limit) or on-screen audio beep when $F_z$ hits the target force so every human press is consistent and repeatable.

### Option B — Motorized 2-Finger Parallel Gripper / SO-101 Arm *(Best Autonomous Robotics Demo)*
- **Hardware:** Two PaXini GEN3 fingertips (`DP-S2015-Elite`) mounted on a parallel gripper (e.g., **SO-101 follower arm** using printable jaws from `Jingyi-Z/lerobot-paxini`, or a Dynamixel / servo parallel gripper).
- **Capabilities:**
  - Exact jaw encoder position $z(t)$ -> gives **true Young's modulus / stiffness** $K = dF_z/dz$ (N/mm) in addition to force-time TPA!
  - **Dual-sided sensing:** Compare left-finger vs right-finger force symmetry to catch lopsided/hollow loaves instantly.
  - **Closed-loop pick-test-sort:** Gently squeeze loaf -> classify PASS vs REJECT -> move PASS loaves to green tray and REJECT loaves to red tray without crushing them!

### Option C — PaXini DexH13 / DexH5 Dexterous Hand *(Flagship Showcase)*
- **Hardware:** Full 4-finger PaXini tactile hand (1,140 ITPU units on DexH13).
- **Capabilities:** Whole-loaf multi-point palpation in a single grasp — simultaneously maps top crust, sides, and bottom firmness across 4 fingers in < 2 seconds!

---

## 2. End-to-End Software Architecture

```mermaid
flowchart LR
    subgraph Hardware["Tactile Acquisition Layer"]
        HS["PaXini High-Speed Board\n(921600 baud, ~91 Hz auto-push)"]
        SC["PaXini Serial Converter\n(921600 baud, ~176 Hz poll)"]
        CSV["Recorded CSV Replay\n(Backup / Offline Dev)"]
        SIM["Viscoelastic Bread Sim\n(Zero-Hardware Dev)"]
    end

    subgraph Core["paxini_bread_qa Engine (Python)"]
        ADAPT["Unified TactileFrame Adapter\n(ts, Fx, Fy, Fz, Nx3 taxels)"]
        CAL["Zero-Offset Calibration\n& EMA / Low-Pass Filter"]
        FSM["Contact Cycle FSM\nIDLE -> LOAD -> HOLD -> UNLOAD"]
        FEAT["12-D Tactile Feature Extractor\n(TPA + Relaxation + Shear + Spatial Grid)"]
        GRADE["Hybrid QA Grader\n(Physics Rubric + Optional RF/MLP ML)"]
    end

    subgraph Outputs["UI, Logging & Actuation"]
        DASH["Live QA Dashboard\n(3D Heatmap + Curve + Pass/Fail)"]
        LOG["Batch QA Log\n(CSV + JSONL Reports)"]
        ACT["Optional Gripper / Arm Trigger\n(Stop-on-Force + Pass/Reject Sort)"]
    end

    HS --> ADAPT
    SC --> ADAPT
    CSV --> ADAPT
    SIM --> ADAPT
    ADAPT --> CAL --> FSM --> FEAT --> GRADE
    GRADE --> DASH
    GRADE --> LOG
    GRADE --> ACT
```

---

## 3. Contact-Cycle Finite State Machine (FSM)

A robust FSM lets you inspect loaf after loaf continuously without pressing a keyboard button every time:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LOADING: Fz >= 0.25 N (contact start)
    LOADING --> HOLDING: dFz/dt near 0 and Fz >= 0.6 N (plateau)
    LOADING --> UNLOADING: Fz drops > 15% from peak (quick tap)
    HOLDING --> UNLOADING: Fz drops > 12% from hold start
    UNLOADING --> EVALUATE: Fz < 0.20 N for 100 ms (release)
    EVALUATE --> IDLE: Compute 12 features, score, emit QA verdict
```

**Why this matters:** Works seamlessly for both **quick 1-second taps** and **2.5-second squeeze–hold–release** cycles!

---

## 4. Standardized Data Schemas

### A. Raw Tactile Recording CSV (Compatible with `paxini-sdk` & Vendor Host App)
Keep one unified CSV schema so recordings from the vendor app, `paxini-sdk`, and our simulator are 100% interchangeable:

```text
timestamp_s,fx_n,fy_n,fz_n,t0_fx,t0_fy,t0_fz,t1_fx,t1_fy,t1_fz,...,tN_fx,tN_fy,tN_fz
```
*(Our script `resources/scripts/paxini_bread_qa.py` also reads vendor host-app `HH-MM-SS.csv` files with `1-2-1x1-X/Y/Z` and `1-2-NxN-X[i]/Y[i]/Z[i]` integer LSB columns automatically!)*

### B. Bread QA Inspection Event (`JSONL` Output)
Every completed bread press appends one JSON record for live dashboards, batch analytics, and ML training:

```json
{
  "sample_id": "loaf_001",
  "timestamp_iso": "2026-12-08T08:15:22Z",
  "bread_type": "white_loaf",
  "sensor_variant": "PX6AX-GEN3-DP-S2015-Elite",
  "verdict": "PASS",
  "grade": "A",
  "quality_score": 91.4,
  "predicted_condition": "fresh_optimal",
  "defect_flags": [],
  "features": {
    "peak_force_n": 1.85,
    "loading_rate_n_s": 3.12,
    "resilience_ratio": 0.74,
    "relaxation_ratio": 0.84,
    "crust_fracture_index": 0.031,
    "effective_friction_mu": 0.14,
    "active_area_fraction": 0.69,
    "spatial_uniformity": 0.78,
    "peak_to_mean_ratio": 1.48,
    "cop_drift_mm": 0.42,
    "contact_duration_s": 2.15,
    "max_shear_n": 0.28
  }
}
```

---

## 5. Fast Team Role Split (3–4 Person Hackathon Team)

1. **Hardware & Sensor Lead:** Mount PaXini sensor, wire USB board, verify `921600` baud stream with `paxini-sdk`, prep & label the 5 bread test samples, build depth-stop / gripper jaw.
2. **Signal Processing & ML Lead:** Calibrate `bread_qa_profiles.json` on real bread recordings, extend `paxini_bread_qa.py` with a live-trained `RandomForestClassifier` (trained on 50–75 real taps), validate accuracy on held-out loaves.
3. **Frontend / Dashboard Lead:** Build a clean real-time web UI (Streamlit or FastAPI + WebSocket + Canvas 3D/2D taxel heatmap) subscribing to the QA engine's JSON stream, showing Pass/Fail, freshness meter, and batch stats.
4. **Pitch & Demo Lead (shared):** Time the 3-minute live demo, prepare backup recorded CSVs, craft slides linking PaXini's triaxial distributed touch to real commercial bakery waste reduction.
