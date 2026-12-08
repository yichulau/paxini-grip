# 03 — Bread QA Science, Tactile Physics & Grading Metrics

How to translate **PaXini 3-axis distributed tactile streams** into bakery-grade Quality Assurance (QA) decisions — grounded in **AACC 74-09** and **Texture Profile Analysis (TPA)**.

---

## 1. Why Bread Needs Tactile QA (The "Baker's Squeeze Test")

Commercial bakeries use vision cameras for loaf height, shape, and crust browning — but **vision is blind to internal crumb mechanics**:
- A **fresh loaf** and a **48-hour stale loaf** look identical on camera; starch retrogradation turns the crumb from an elastic moist foam into a stiff, viscous solid.
- An **underbaked / soggy loaf** looks golden on the outside, feels soft on initial touch, **but fails to spring back** (plastic collapse instead of elastic recovery).
- An **overbaked / dry loaf** exhibits high initial stiffness and brittle micro-fractures in the crust.
- **Hollow cavities / uneven proofing / bruised loaves** show asymmetric spatial force distribution across the PaXini taxel array.

---

## 2. Non-Destructive Probing Protocol (The "Safe Squeeze-Hold-Release" Cycle)

Traditional lab TPA crushes a cut bread cylinder by 40–50%, destroying the loaf. For **non-destructive inline QA** with a PaXini sensor, use a controlled **15–20% deformation (or force-capped) probe**:

### Recommended Probing Sequence (~2.5 seconds per loaf)
1. **Zero Baseline (Unloaded):** Ensure $|F_z| < 0.05\text{ N}$ for 0.3 s before contact.
2. **Phase 1 — Controlled Compression (~0.6 s):** Press smoothly at ~10–20 mm/s until reaching target indentation (e.g., 5–8 mm) **or** safety force cap:
   - Soft brioche / sandwich loaf: **cap at `2.5–3.5 N`** (never crush permanently!)
   - Artisan sourdough / crusty baguette: **cap at `5.0–8.0 N`**
3. **Phase 2 — Viscoelastic Hold (~1.0 s):** Hold position steady for ~0.8–1.0 s.
   - Fresh elastic crumb decays modestly and stabilizes cleanly.
   - Soggy/underbaked dough creeps downward sharply (large stress relaxation).
   - Stale rigid bread barely relaxes (high residual force).
4. **Phase 3 — Controlled Release (~0.6 s):** Retract at the same speed.
   - Fresh bread pushes back against the sensor during retraction (**high elastic energy recovery**).
   - Soggy/squished bread detaches early (**near-zero rebound**).
5. *(Optional for 2-Tap TPA Mode)* **Second Gentle Tap (~0.8 s after release):** Compare $F_{\text{peak},2} / F_{\text{peak},1}$ to directly compute **Cohesiveness** and **Springiness**.

---

## 3. Exact Features Computed from PaXini Data

Given a time series of PaXini frames $\{ (t_k, F_{x,k}, F_{y,k}, F_{z,k}, \mathbf{G}_k) \}$ where $\mathbf{G}_k \in \mathbb{R}^{M \times 3}$ is the $M$-taxel distributed force grid (e.g., $M = 52$ for `DP-S2015-Elite` or $M = 135$ for `DP-L3530-Omega`):

### A. Normal Force & Temporal TPA Features

| # | Metric | Formula | Fresh Optimal | Stale / Hard | Underbaked / Soggy | Overbaked / Brittle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Peak Firmness** ($F_{\text{peak}}$) | $\max_k F_{z,k}$ (N) | Mid-low (1.2–2.6 N soft; 2.8–5.5 N crusty) | High (> 3.2 N soft) | Low (< 1.2 N) | Very high (> 4.5 N) |
| 2 | **Loading Stiffness Rate** ($K_t$) | $\frac{F_{\text{peak}} - F_{\text{contact}}}{t_{\text{peak}} - t_{\text{contact}}}$ (N/s) *(or $dF_z/dz$ in N/mm if gripper encoder available)* | Moderate linear ramp | Steep ramp | Flat / sluggish ramp | Steep + jagged |
| 3 | **Elastic Resilience Ratio** ($R_E$) | $\frac{\int_{\text{unload}} F_z(t)\,dt}{\int_{\text{load}} F_z(t)\,dt}$ | **High (0.58–0.85)** | Moderate (0.45–0.65) | **Very Low (< 0.35)** | Low–moderate (0.30–0.55) |
| 4 | **Stress Relaxation Ratio** ($\rho_{\text{relax}}$) | $\frac{F_z(t_{\text{hold\_end}})}{F_z(t_{\text{hold\_start}})}$ | Balanced (0.76–0.90) | Very high (> 0.91, rigid) | **Low (< 0.65, collapses)** | Very high (> 0.92) |
| 5 | **Crust Micro-Fracture Index** ($C_{\text{frac}}$) | $\text{RMS}(\Delta^2 F_z)$ during loading normalized by $F_{\text{peak}}$ | Low for soft bun; crisp peaks for baguette | Moderate | Very low (mushy) | **High spikes (cracking/brittle)** |
| 6 | **2-Tap Recovery** *(optional)* | $F_{\text{peak},2} / F_{\text{peak},1}$ | > 0.85 | 0.70–0.85 | < 0.60 (stays dented!) | Drops if crust cracked |

### B. 3-Axis Shear & Surface Quality Features (Unique PaXini Advantage!)

| # | Metric | Formula | What It Detects |
| :--- | :--- | :--- | :--- |
| 7 | **Effective Friction / Shear Ratio** ($\mu_{\text{eff}}$) | $\frac{\text{median}\left(\sqrt{F_x^2 + F_y^2}\right)}{\text{median}(F_z)}$ during contact | Detects **slip** during robotic gripping, floury dry crust (low $\mu$), or tacky/gummy underbaked spots (elevated lateral drag) |
| 8 | **Shear Energy / Slip Burst** | $\max_k \left\|\frac{d\mathbf{F}_{xy}}{dt}\right\|$ | Instantaneous slip or crust-buckling alert -> triggers grip adjustment |

### C. Distributed Taxel Grid Spatial Features (Unique PaXini GEN3 Advantage!)

| # | Metric | Formula | What It Detects |
| :--- | :--- | :--- | :--- |
| 9 | **Active Contact Area Fraction** ($\alpha_{\text{area}}$) | $\frac{\#\{i : g_{z,i} \ge \tau_{\text{taxel}}\}}{M}$ | Soft fresh bread wraps around the fingertip (**high contact area**); hard stale crust contacts only a tiny point (**low contact area**) |
| 10 | **Spatial Uniformity Score** ($U_{\text{spatial}}$) | $1 - \text{clamp}\left(\frac{\sigma(\mathbf{g}_{z,\text{active}})}{\mu(\mathbf{g}_{z,\text{active}}) + \epsilon},\ 0,\ 1\right)$ | Uniform crumb yields smooth dome loading (**high uniformity > 0.60**); **hollow air pockets, hard lumps, or foreign objects** create sharp local pressure spikes (**low uniformity < 0.45**) |
| 11 | **Pressure Concentration Ratio** ($P_{\text{peak/mean}}$) | $\frac{\max_i g_{z,i}}{\text{mean}_{i \in \text{active}}(g_{z,i})}$ | Flags localized hard spots, burnt crust edges, or foreign inclusions |
| 12 | **Center-of-Pressure Drift** ($\Delta \text{CoP}$) | Displacement of weighted active-taxel centroid between start & end of hold | Large CoP shift during a straight vertical press reveals **asymmetric collapse / hollow cavity under one side of the sensor** |

---

## 4. Bread Quality Grading Rubric (0–100 Score)

Our reference scoring model in [scripts/paxini_bread_qa.py](scripts/paxini_bread_qa.py) evaluates each loaf against its bread-type target band ([scripts/bread_qa_profiles.json](scripts/bread_qa_profiles.json)):

- **Firmness Score (30% weight):** Gaussian/band score around ideal $F_{\text{peak}}$ and loading stiffness $K_t$.
- **Resilience & Springback Score (30% weight):** Rewards high elastic unload-to-load energy ratio $R_E$ and healthy viscoelastic relaxation $\rho_{\text{relax}}$.
- **Spatial Uniformity Score (20% weight):** Rewards smooth distributed contact ($U_{\text{spatial}}$) and expected contact-area wrap ($\alpha_{\text{area}}$) without abnormal CoP drift.
- **Crust / Surface Score (20% weight):** Evaluates crust micro-fracture index $C_{\text{frac}}$ (low for soft loaves; moderate-crisp for artisan/baguette) and safe shear ratio $\mu_{\text{eff}}$.

### Final QA Verdicts

| Score Range | Grade | Verdict | Action on Line |
| :--- | :--- | :--- | :--- |
| **80 – 100** | **Grade A** | `PASS — FRESH OPTIMAL` | Ship / Retail shelf |
| **65 – 79** | **Grade B** | `WARN — ACCEPTABLE / DAY-OLD` | Secondary / Discount / Monitor oven batch |
| **< 65** *(or critical defect flag)* | **Grade C / F** | `REJECT — DEFECT DETECTED` | Divert to reject bin + log root cause (`STALE_HARD`, `UNDERBAKED_SOGGY`, `OVERBAKED_BRITTLE`, `HOLLOW_OR_UNEVEN`, `EXCESS_FORCE_BRUISE_RISK`) |

---

## 5. Damage-Free Gripping Rule (Closing the Loop)

If your PaXini sensor is mounted on a gripper or robotic arm, use a **real-time compliance safety guard**:
1. Close jaws slowly while streaming $F_z$ at ~90 Hz.
2. **Touchdown trigger:** $F_z \ge 0.2\text{ N}$ -> record contact position $z_0$.
3. **Safe inspection stop:** Immediately halt closing when $F_z \ge F_{\text{inspect}}$ (e.g., `2.0 N` for soft buns) OR displacement reaches `6 mm` — whichever occurs first.
4. **Anti-bruise abort:** Emergency-open jaws if $F_z > F_{\text{max\_safe}}$ (e.g., `4.0 N` for soft buns) or sudden shear slip ($\mu > 0.75$) is detected.
