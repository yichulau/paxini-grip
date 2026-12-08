# 05 — Hackathon Demo Choreography, Bread Staging & Pitch Guide

How to make judges remember your **PaXini Bread QA** demo.

---

## 1. The Winning Story (30-Second Hook)

> *"Industrial bakeries spend millions on vision cameras — yet cameras cannot tell a fresh loaf from a 2-day-old stale loaf, an underbaked soggy center, or a hollow pocket inside the crust. Today, quality control either destroys loaves in lab compression tests or relies on inconsistent manual squeezing. Using **PaXini's 3-axis distributed tactile sensor**, we digitized the baker's touch: in one gentle, non-destructive 2-second press under 3 Newtons, our system measures crumb firmness, elastic springback, viscoelastic relaxation, crust crispness, and spatial crumb uniformity — grading every loaf in real time without bruising it."*

---

## 2. Staging 5 Physical Bread Samples for Live Judging

Buy **one pack of identical soft buns or sliced/unsliced loaves** so all samples look visually similar (proving touch beats vision!):

| Sample Label | How to Prepare Before Demo | What Vision Sees | What PaXini Feels & Flags |
| :--- | :--- | :--- | :--- |
| **#1 Fresh Optimal** | Keep sealed in plastic bag until demo | Identical golden bun | Soft peak (~1.8 N), high springback (>70%), uniform dome heatmap -> **PASS (Grade A, ~92/100)** |
| **#2 Stale / Hard** | Leave uncovered in open air 12–24 h (or dry lightly in oven at 100 °C for 8–10 min without browning!) | Looks identical! | High stiffness & peak force (>3.4 N), small contact patch -> **REJECT (`STALE_HARD`)** |
| **#3 Underbaked / Soggy** | Steam or mist bottom/interior lightly with water 5 min before demo | Looks identical! | Low peak force (<1.1 N), **collapses & fails to rebound** (resilience <35%) -> **REJECT (`UNDERBAKED_SOGGY`)** |
| **#4 Overbaked / Brittle Crust** | Toast briefly until crust is rigid & dry | Slightly darker or similar | High stiffness + **high-frequency crust fracture spikes** in $F_z$/shear -> **REJECT (`OVERBAKED_BRITTLE`)** |
| **#5 Hidden Hollow Defect** | Carefully scoop out an internal air cavity from the underside (invisible from top!) | **100% invisible from above!** | **Asymmetric 52-taxel heatmap + Center-of-Pressure drift** -> **REJECT (`HOLLOW_OR_UNEVEN`)** |

> **Showstopper moment for judges:** Place Sample #1 (Fresh) and Sample #5 (Hidden Hollow) side by side. Ask a judge: *"Can you tell which one is defective just by looking?"* Then press both with the PaXini sensor — the live 3D taxel heatmap exposes the internal void immediately!

---

## 3. 3-Minute Live Demo Script

- **0:00–0:30 — Problem:** Show two identical-looking buns. Explain why camera QA fails on freshness, soggy underbaking, and hidden internal voids, and why lab TPA machines destroy the loaf.
- **0:30–1:00 — Hardware & PaXini Advantage:** Hold up the PaXini GEN3 sensor. Highlight why PaXini is uniquely suited here: **3-axis force (normal + shear) across 52–135+ taxels** in a compact, food-wrappable Hall-effect fingertip (unlike fragile optical gels that tear on crusty crumbs).
- **1:00–2:15 — Live Inspection Demo:**
  1. Press **Fresh Bun #1** -> live heatmap blooms smoothly, springback curve rebounds -> **GREEN PASS (90+)**.
  2. Press **Stale Bun #2** -> steep force spike, narrow contact patch -> **RED REJECT (`STALE_HARD`)**.
  3. Press **Soggy Bun #3** -> flat curve, no elastic recovery -> **RED REJECT (`UNDERBAKED_SOGGY`)**.
  4. Press **Hidden Hollow Bun #5** -> lopsided heatmap + CoP drift -> **RED REJECT (`HOLLOW_OR_UNEVEN`)**.
- **2:15–2:45 — Technical Depth & Impact:** Briefly flash the real-time TPA metrics (adapted from AACC 74-09), closed-loop anti-bruise force limit (`< 3 N`), and batch analytics (early oven drift warning before a 1,000-loaf batch is ruined).
- **2:45–3:00 — Vision:** Inline robotic gripper QA cell for commercial bakeries, central kitchens, and retail grocery freshness sorting.

---

## 4. Stage-Proof Backup Plan (Never Fail Live!)

1. **Pre-record real PaXini CSVs** for all 5 bread samples 1 hour before judging (`paxini-record` or `paxini_bread_qa.py --record`).
2. Add a single hotkey/CLI flag (`--mode csv --csv golden_demo.csv`) that replays real sensor frames through the exact same live dashboard.
3. Keep a **spare USB-C data cable** (verify it carries data, not charge-only!) and a pre-tested food-safe nitrile fingertip cover.
4. Always run **`calibrate()`** once right before the judges walk up to your booth so baseline drift is zeroed out.

---

## 5. Anticipated Judge Q&A

- **Q: Is the sensor food-safe / hygienic on a real bakery line?**
  - *A:* PaXini GEN3 sensors are IP65-sealed elastomers with no exposed optical gel. In production, the fingertip mounts inside a thin disposable food-grade silicone/PE sheath (zero-calibrated in software in 0.2 s) and wipes down cleanly between shifts.
- **Q: Why not use a single cheap load cell or FSR?**
  - *A:* A single-axis FSR only gives scalar force — it cannot detect **spatial crumb voids/unevenness** (needs PaXini's 52–239 taxel array), **crust slip/stickiness** (needs triaxial `Fx, Fy` shear), or prevent uneven edge pinching during robotic grasping.
- **Q: Doesn't squeezing the bread damage it?**
  - *A:* Our closed-loop safety cap limits indentation to ~15% strain (`< 2.5–3.0 N` for soft bread), staying strictly inside the loaf's reversible elastic regime — gentler than a human shopper squeezing a bag at the supermarket!
- **Q: How does it adapt to different bread types (brioche vs sourdough)?**
  - *A:* Each SKU loads its own target rheology profile (`bread_qa_profiles.json`), or learns its baseline in 60 seconds from 10 reference "golden loaves" off the oven line.
