# Test protocols

Every test starts the same way, in `Session.prepare()`:
1. **Home** the rig once per session. Zero the sensors with the probe in **free air**.
2. **Find the surface.** Step down 1 mm at a time until any fingertip reads ≥ 0.1 N (1 count). Back off, then step 0.1 mm at a time to refine. Pass `--surface-hint <mm>` to skip most of the approach.
3. **Park** 2 mm above the surface (pre-travel), wait 1 s, then run the press program.

Depth in the analysis is always measured **from the contact point**, which is the first frame where the summed Fz reaches 0.1 N. The reported force is the **mean Fz across the three fingertips**, in N per fingertip, unless stated otherwise. The sample is **25 mm thick** by default, as two 12.5 mm slices per AACC 74-09; change it with `--thickness`.

| Test | CLI | Rig command (25 mm sample) | Key outputs |
|---|---|---|---|
| Firmness | `run firmness` | `PRESS 8.75 1.7 0` | `firm_f25`: force at 25 % strain; `firm_modulus_n_mm` |
| TPA | `run tpa` | `TPA 12 1.7 5` | hardness, springiness, cohesiveness, gumminess, chewiness, resilience |
| Stress relaxation | `run relaxation` | `PRESS 8.75 1.7 10` | `relax_pct`, `relax_tau_s`, `relax_f0` |
| Crumb uniformity | `run uniformity` | `PRESS 8.75 1.7 1` | `unif_sensor_cv`, taxel active count, spread, CV |
| Crust crispness | `run crust --side crust` | `PRESS 8 0.5 0` | `crust_drops`, `crust_drops_per_mm`, `crust_mean_drop_n` |
| Dough poke | `run poke --product dough` | `POKE 12 5 2` (retract 0.5 mm/s) | `poke_springback`, `poke_relax_pct`, proof call |

The **standard panel** (`paxini-grip panel`) is TPA followed by relaxation, each on a fresh spot. It produces the 11 features used by the ML model.

## 1. Firmness (AACC 74-09 style)
* **Reference method:** AACC 74-09 compresses a 25 mm stack (2 × 12.5 mm) with a 36 mm flat probe at 1.7 mm/s (100 mm/min). Firmness is the force at 25 % compression (6.25 mm).
* **Ours:** the same speed and strain, but with three 15 mm curved fingertips instead of one 36 mm plate. The number is **not** directly comparable with published AACC values in N, because the contact area differs. It **is** comparable within this rig, and it tracks staling the same way. To relate the two, measure 5–10 loaves on both rigs and fit a line. If a lab TA isn't available, a kitchen scale under the platform gives a rough check.
* **Outputs:** `firm_f25` (mean), `firm_f25_s{0,1,2}` (per fingertip), and `firm_modulus_n_mm` (secant slope from 5 % to 25 %).

## 2. Texture Profile Analysis (TPA): double press
* Two compressions to **40 %** at 1.7 mm/s, returning to the start position in between, with a **5 s** pause.
* With A1 and A2 as the work under compression strokes 1 and 2 (∫F dx from contact), and A1↑ as the work recovered on upstroke 1:
  * **hardness** = peak force, cycle 1
  * **springiness** = (contact-to-peak distance, cycle 2) ÷ (cycle 1). A lower surface on the second touch means less height was recovered.
  * **cohesiveness** = A2 ÷ A1
  * **gumminess** = hardness × cohesiveness
  * **chewiness** = gumminess × springiness
  * **resilience** = A1↑ ÷ A1
* **Expected trend with staling:** hardness ↑, and springiness, cohesiveness and resilience ↓.

## 3. Stress relaxation
* Compress to 25 % (+0.5 mm margin), **hold 10 s**, then retract.
* `relax_f0` is the force at the start of the hold and `relax_fend` the mean over the last 0.5 s. `relax_pct` = (F0 − Fend)/F0. `relax_tau_s` is the time to fall 63 % of the way to Fend.
* Fresh crumb is more viscous: it relaxes more and faster. Staled (retrograded) crumb behaves more like an elastic solid.

## 4. Crumb uniformity
* Compress to 25 %, hold 1 s. The 3 fingertips land on 3 spots 28 mm apart.
* **Across spots:** `unif_sensor_cv` is the coefficient of variation of the hold force across the fingertips, and `unif_sensor_range_ratio` is max/min. An uneven crumb (big holes or dense streaks) gives a high CV.
* **Within a spot:** these come from the mean 52-taxel map during the hold. `unif_tax_active` is the number of taxels ≥ 0.05 N. `unif_tax_spread_mm` is the weighted radius of the pressure footprint. `unif_tax_cv` and `peak_ratio` measure how lumpy the map is. Large air cells show up as holes in the map.

## 5. Crust crispness (force-drop count)
* Lay the loaf **crust-up** and press 6 mm at a **slow 0.5 mm/s**, which gives about 160 frames per mm.
* A 5-frame median filter removes ±1-count flicker. A drop is counted when force falls ≥ 0.2 N below its running peak.
* Outputs: drops per fingertip, `crust_drops_per_mm` and the mean drop size. A crisp fresh crust gives many small fractures. A day-old crust goes leathery and gives fewer.
* At 80 Hz we catch the fracture *events* but not the acoustic-scale detail. Optionally, record audio alongside (see the stretch goals).

## 6. Dough poke test
* This digitises the baker's finger-poke test: 10 mm at 5 mm/s, hold 2 s, then retract **slowly at 0.5 mm/s** so the fingertip follows the dough as it springs back.
* `poke_springback` is the fraction of the poke depth the dough pushed back while still touching the finger.
* **Proof call:** ≥ 0.60 → under-proofed (springs back fast), 0.25–0.60 → proofed, < 0.25 → over-proofed (the dent stays). **These thresholds are an ASSUMPTION** from the simulator. Calibrate them against the bakers' own poke calls, using `--notes "baker: under"` for example.

## Sensitivity risk
A fingertip has about 1/6 of the contact area of a 36 mm AACC plate, and Fz is reported in **0.1 N counts**. On very fresh, soft bread, expect only about **0.5–1 N per fingertip at 25 %**, i.e. 5–10 counts, and much less per taxel. Test this on day one. Mitigations, from simplest to most work:
1. Use deeper strain: 40 % (TPA) instead of 25 %.
2. Stack 3 slices (37.5 mm) and keep the same strain.
3. Fit a flat 20 mm cap (3D-printed) over each fingertip to spread the load evenly.
4. Average 3–5 presses per sample. Use the resultant Fz rather than single taxels.
5. Report the curve area (work), which integrates many frames and is much less quantised than a single force value.

## Repeatability checklist
* Same slice thickness (use a slicing guide), crumb side up, test area clear of the crust edge.
* Room temperature and time since slicing recorded in notes. Test slices within 10 min of cutting, because they dry out.
* Re-zero the sensors every 30 min, or after any bump or cover change.
* Each spot is pressed only once per test. The panel moves to a fresh spot between TPA and relaxation.

## 7. Dough stickiness (Chen–Hoseney style pull-off) — `run stickiness`
* **Reference idea:** a probe presses dough, then retracts. **Peak stickiness** = peak pull-off force; **adhesion work** = area under the tensile curve. Published parameters (Chen–Hoseney): contact force 0.4 N, trigger 0.05 N, contact 0.1 s, speed 0.5 mm/s, retract 4 mm.
* **Ours (position-controlled approximation):** `STICK` — shallow press (~2 mm + pre-travel) at 0.5 mm/s, hold 0.1 s, retract ≥4 mm at 0.5 mm/s then return to start. Host scores `stick_peak_pull_n` (peak tensile |Fz|) and `stick_work_nj` (N·mm).
* **Can Paxini sense pull?**
  * **GEN4 resultant Fx/Fy/Fz:** yes in principle — signed int16 @ 0.05 N/LSB; after our sign flip, **pressing = positive Fz**, so **pull/adhesion = negative Fz**. Flagged in features as `stick_has_tension`.
  * **Per-taxel Fz:** **no** — uint8 compression-only. Stickiness uses the **resultant**, not the taxel map.
  * **GEN3 resultant:** Fx/Fy int8, Fz **uint8** → compression-only on the wire. Stickiness on GEN3 needs a workaround (host-side inference from loss-of-contact) or an HX711 under a sticky fixture — **not recommended**; use GEN4.
* **Food-safe flat/silicone cap is required** so the dough can wet a flat face; bare domes often release with no measurable pull.
* Pass/fail band (ASSUMPTION): `stick_peak_pull_n` in 0.05–1.5 N — tune with bakers.

## 8. Three-fingertip grip / squeeze — `run grip`
* Same motion as crumb uniformity (25 % press, 1 s hold). Scored as soft-gripper handling for fragile bakery items: mean force, **pressure P = F/A** (`grip_pressure_kpa`), sensor CV, peak shear Fx/Fy.
* Example from the write-up: 2 N over 4 cm² = 5 kPa. Our default area is one ~15 mm flat cap (≈1.77 cm²) — **measure your cap and set `FINGERTIP_AREA_M2`**.
* Pass/fail band (ASSUMPTION): 0.5–15 kPa.

## Pass / fail
* Dashboard and `features.pass_fail(test, feats)` compare the key metric to `config.PASS_FAIL` bands.
* Status is **pass** / **fail** / **n/a**. Thresholds are starting guesses — calibrate on day 2 against baker ratings.

## Squeeze (gripper, board 2)
`paxini-grip squeeze --mock` (hardware: `--rig-port … --sensor-port …`; board 2 port from `config.BOARDS`).
Jaws close ~2 mm/s; host sends `GHOLD` when mean jaw Fz ≥ `--force-limit` (3 N), hold 2 s, `RELEASE`.
Features: `squeeze_stiffness_n_mm`, `squeeze_deform_mm`, `squeeze_relax_pct`, `squeeze_balance`, `squeeze_pressure_kpa`.
Pass/fail on stiffness (`PASS_FAIL["squeeze"]`).

## Handheld probe (board 3)
`paxini-grip handheld --mock --site HCMC-1 --baker An --presses 3`. Each press is saved to
`data/sessions/handheld/*.csv|json`. Features: `probe_peak_n`, `probe_rise_s`, `probe_hold_cv`, `probe_tilt`, `probe_impulse_ns`.

## Vision
`paxini-grip vision --mock` or `--image top.jpg --slice cut.jpg --mm-per-px 0.12`.
Crust L\*a\*b\* + browning index, crumb cell count / mean area / CV / porosity, size + aspect + solidity.
Bands in `config.VISION_PASS_FAIL`. The dashboard's **Full QA** button runs firmness + stickiness + squeeze + camera and
shows a vision-vs-touch table with one combined verdict (in mock, stickiness is shown but not scored because the
mock has no adhesion).
