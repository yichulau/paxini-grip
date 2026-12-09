# Bread QA (touch-based) in 3 days: summary
1. Goal: a small press pushes into bread at a fixed depth and speed (the industry AACC 74-09 test: 25% squeeze at about 1.7 mm/s) and logs force, so software can call PASS/FAIL (fresh/stale, good/bad proof).
2. Buy today (Malaysia, Cytron): a 1 kg load cell + HX711 (RM14.90) and an Arduino. If you have a 3D printer, use it as the press. If not, buy a NEMA17 + T8 lead-screw stage (about RM130–340) or a 12 V actuator (RM139).
3. PaXini: if you don't already have the sensor plus its Serial Converter Board, it won't arrive in 3 days (9–30 days from China, ¥199 sensor + ¥50 board, or about $29 + $56 at Robotopian). Build on the load cell now and add PaXini later.
4. Biggest risk: PaXini's real output in its manual is 0.1 N steps at about 83 Hz (the marketing says 0.01 N). Fresh bread under a fingertip-size sensor only pushes about 0.3–2 N, so put the load cell in series as the accurate reference.
5. Reference numbers: white bread firmness is about 2 N on day 1 and about 3.6–4.9 N by day 3–5 (36 mm probe). Bread firms fast in the first 4 days, which makes "age" an easy label.
6. Day 1: build the press, calibrate with weights (50–500 g), and save clean force curves. Day 2: collect 80+ labeled presses and train thresholds or a simple sklearn model. Day 3: build the PASS/FAIL screen (Streamlit), run a blind test, and record a demo.
7. Other risks: crust or edge under the probe, drying/staling during tests, temperature drift, and pressing the same spot twice. Always test the slice centre and re-zero each session.
8. Python SDK for PaXini (pip paxini-sdk): https://github.com/Jingyi-Z/paxini-sdk. Manual: https://ae01.alicdn.com/kf/Sb3bb102e88c14079845f912544c3a4aeV.pdf
9. Buy PaXini: https://robotopian.com/collections/paxini-robot or https://mall.paxini.com (overseas sales: sales_global@paxini.com). Load cell: https://my.cytron.io/p-1kg-load-cell-with-hx711-amplifier
10. The full playbook (rig, code, BOM, test protocol, hour-by-hour plan) is in the bread-qa-tactile skill (SKILL.md).
