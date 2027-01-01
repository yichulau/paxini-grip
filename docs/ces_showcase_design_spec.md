# CES Showcase — UX Design Spec (WS-E, PAXINI-CES-ML-001)

Scope: the audience-facing CES demonstration flow. It is built entirely in Rerun
(`rerun-sdk`), in dedicated modules that do not touch the live challenge runner:

| Module | Role |
| :--- | :--- |
| `paxini_grip/showcase_flow.py` | The one state machine: 8 stages, 3 modes, hardware health, finger layout (IMRL / TIMR / IM, derived views), model identity check, honest reveal (UNCERTAIN / OUT OF DISTRIBUTION / NOT BREAD), measured characteristics, recorded-fixture loading, `TouchSegmenter` (live and replay), WS-A gate adapter |
| `paxini_grip/showcase_rerun.py` | The one Rerun layout: blueprint adapting to 2 or 4 fingers, markdown cards, 85-taxel domes, contact timeline, loading/release curves, `ShowcaseDirector` (drives live boards and replays identically), `.rrd` replay recording, headless screenshots, live board loop |
| `tests/test_showcase_flow.py` | Stage transitions, modes (Mode B never blind), honest abstention, REPLAY labelling, all three finger layouts, segmentation, end-to-end replays through the shipped model |

Replays and tests never open a serial port. Only `python -m paxini_grip.showcase_rerun live`
opens the boards, through the existing `tactile_mapper._open_boards` / `_BoardWorker`
(single `sensor.stream_auto_push_resilient` gateway), and takes the finger configuration they report.

---

## 1. Audit — top findings in the current challenge / Rerun demo flow

Files audited: `paxini_grip/challenge_runner.py`, `paxini_grip/rerun_ui.py`,
`paxini_grip/cli.py`, `docs/demo_runbook.md`, and `models/bakery_tacnet_v2_meta.json`.

| # | Finding | Where | Impact on CES |
| :-: | :--- | :--- | :--- |
| 1 | **Silent untrained-model fallback.** When the model file is missing, the runner logs one line and continues with `TacNet91Hz.create_bootstrap_model()` ("Gen 0"). The `challenge` CLI defaults to the legacy `models/paper_bag_tacnet.npz`, not the Gen 5 `bakery_tacnet_v2.npz`. | `challenge_runner.py` `run_paper_bag_challenge` (model load block); `cli.py` `challenge --model` default | Judges could see predictions from an untrained physics bootstrap. **WS-A owns the fix.** The showcase refuses to start without a verified model (see §4). |
| 2 | **Mechanical explanations that were never measured.** Each class has a fixed spoken template ("crisp flaky crust, pass", "hardened crumb, reject", "soft rebound, pass"), spoken whatever the touch measured. `factory_qa_verdict` adds root-cause advice from heuristic thresholds ("Check proofer & mixer"). | `models/bakery_tacnet_v2_meta.json` `spoken_templates`; `features.factory_qa_verdict` used by `rerun_ui` | Violates "no fabricated explanations". The showcase never reads `spoken_templates` and never prints a root cause. |
| 3 | **Confidence is overstated and OOD answers are forced.** The reveal shows `Confidence: x%`, and the spoken line says "N percent sure". The Gen 5 metadata records only temperature scaling (`T = 1.1995`), with no reliability or ECE figure. On OOD the card still titles "closest: X", and the voter says "Closest match is X at N percent". | `_format_reveal_markdown`, `MultiTouchVoter.push`, `assess_prediction_confidence` | The audience sees calibrated-looking certainty that has not been verified. The showcase labels the number by the evidence level actually present (§6). On OOD it shows no class. |
| 4 | **No distinction between demo modes.** `--blind` only means "camera off". `mode` is the operator's learn/eval toggle. Nothing separates blind identification from known-product QA, so the stronger SKU-conditioned freshness figure (`sku_conditioned_freshness_acc` 0.891) could be quoted for a blind run (joint 6-class 0.742). | `run_paper_bag_challenge` flags; reveal card | The risk is misrepresenting what the model can do blind. The showcase has three explicit modes, and Mode B can never be labelled blind (§3). |
| 5 | **Recorded playback is never labelled.** The runbook falls back to `paxini-rerun --csv …real_capture.csv` and a backup video. `replay` / `replay-dataset` exist, but no viewer carries a REPLAY banner. Runbook item 5 still says "Backup video + mock mode". | `docs/demo_runbook.md` fallbacks; `cli.py replay*` | A recording could pass for a live touch. The showcase derives REPLAY from the data source, and it cannot be switched off for replay sources (§5). |
| 6 | **No explicit stage model.** The reveal card is one ~130-line formatter with 14 keyword flags. The stage is implied by `latest_pred`, `enroll_state`, `pending_feedback`, `exploration_status` and so on, inside a ~1,100-line loop. Reset is the `r` key, and it only resets the exploration. | `_format_reveal_markdown`, main loop | Behaviour is hard to rehearse, there is no clean "next visitor" reset, and stages cannot be tested. |
| 7 | **Hardware readiness and finger configuration are invisible.** There is no health badge (rate, firmware, calibration, taxel count). Faults appear as one text line. The blueprint fallback hardcodes `Ring-Tip`/`Little-Tip`, while the recordings use `Index-Tip`/`Middle-Tip` (2-finger glove) or Thumb/Index/Middle/Little (4-sensor glove). | `DEFAULT_FINGER_SPECS`, `build_challenge_blueprint` | Wrong panel titles are possible, and a stale or uncalibrated glove cannot be seen at a glance. |
| 8 | **Engineering density on an audience screen.** Six panels plus a model-evolution curve, recursive-learning telemetry, a 1-key legend, and an "Impossible with Camera / Load Cell" evidence table. Derived ratios are labelled with mechanical names (`Compliance`, `Spring-Back %`) that imply displacement, which a glove does not measure. | `build_challenge_blueprint`, reveal evidence table | It is hard to read from 2 m away, and the mechanical claims go beyond the measurement. |
| 9 | **No loading/release curve in the challenge layout.** The runbook promises a hysteresis loop. The challenge shows only a force–time strip. | `build_challenge_blueprint` | The most persuasive physical evidence is missing. |
| 10 | **Runbook promises the model cannot keep.** The script promises verdicts like "Underbaked", "Hollow Crumb" and baguettes. The deployed Gen 5 model covers croissant, soft bun and white sandwich bread × fresh/stale. | `docs/demo_runbook.md` live script | An on-stage mismatch. The showcase shows only classes in the loaded model's `class_names`. |

---

## 2. The 8-stage flow

`ShowcaseSession` (in `showcase_flow.py`) implements the flow. Every transition is
in an explicit table, and any other move raises `InvalidTransition`.

```
 1 READY ──start──▶ 2 AWAITING_CONTACT ──onset──▶ 3 LIVE_CONTACT ──release──▶ 4 ANALYSING
   ▲                      ▲   ▲                        │ reject (brush)            │
   │ health fault         │   └────────────────────────┘                           ├─ more touches ─▶ 5 REQUEST_TOUCH ──onset──▶ 3
   │ (any stage)          │                                                        └─ decide ───────▶ 6 REVEAL
   │                      └──────── complete_reset ◀── 8 RESET ◀── reset ── 7 MEASURED_CHARACTERISTICS ◀── 6
```

| Stage | Panel focus | Entry condition | Exit |
| :-: | :--- | :--- | :--- |
| **1 · Glove connected & calibrated** | Health badge (source, firmware, finger configuration, rate, calibration, faults), model identity (name, generation, SHA-256 prefix, classes, calibration evidence). Readiness: `READY` / `DEGRADED` / `NOT READY`, with reasons. | Session created or a hardware fault | `start()` only when readiness is `READY` |
| **2 · Waiting for contact** | Calm prompt with the mode's first touch instruction. Domes idle. | Ready, or after reset | `contact_onset()` |
| **3 · Live tactile activity** | One 85-taxel dome per active finger (2 or 4 panels), pressure colours and shear arrows. Contact timeline: Fz, \|Fxy\| and contact area for each finger. | Contact onset (canonical `voxel_map.is_fingertip_contact`) | `contact_release(touch)` or `reject_touch()` for brushes |
| **4 · Analysing compression & release** | Loading (teal) and release (amber) curves of total Fz against contact area. Loading and release durations. | Touch released | `analyse(model_output)` |
| **5 · Another informative touch** | Touch progress `n / min (max)` and a guidance prompt for the next touch (Mode C plan, or a "different spot" retry when the result is inconclusive). | The mode's minimum is not reached, or the result is UNCERTAIN/OOD with touches left | `contact_onset()`, or `finish_early()` (operator; minimum reached) → 6 with the touches so far |
| **6 · Prediction reveal** | Large result card. See §6 for the outcome states. | Minimum touches reached, and the result is confident or touches are exhausted | `show_measured_characteristics()` |
| **7 · Measured tactile characteristics** | Table of measured quantities only (§7), for each touch and each finger. | After the reveal | `request_reset()` |
| **8 · Reset & retry** | "Ready for the next sample" card. Clears touches, reveal and curves, and keeps the model, mode, configuration and replay state. | `request_reset()` from any stage except 1 | `complete_reset()` goes to 2 if hardware is ready, otherwise to 1 |

A hardware fault (`update_health()` → not READY) sends any stage back to 1 and
discards the in-progress touches. A result is never revealed on degraded data.

---

## 3. Modes — visual and behavioural contract

| | **Mode A · Blind Identification** | **Mode B · Known-Product Quality Inspection** | **Mode C · Active Tactile Exploration** |
| :--- | :--- | :--- | :--- |
| Header badge | `MODE A · BLIND IDENTIFICATION` | `MODE B · KNOWN-PRODUCT QUALITY INSPECTION` | `MODE C · ACTIVE TACTILE EXPLORATION` |
| Subtitle | "Unidentified sample — no product information given to the model" | "Product declared by operator: *X* — freshness estimate only. **Not a blind test.**" | "Guided multi-touch exploration — no product information given" |
| Product identity input | **Rejected** if supplied | **Required**, and it must be a product in the model's catalogue | **Rejected** if supplied |
| `is_blind` | `True` | **Always `False`** (enforced in `ModeProfile` validation and asserted in tests) | `True` |
| Touches (min / max) | 1 / 2 | 1 / 2 | 3 / 5, with a complementary-touch plan |
| Output | Product + freshness condition from the joint class set | Freshness condition **within the declared product's classes only** (probabilities renormalised over that product), plus factory verdict | Product + freshness condition from the mean of the per-touch probabilities |
| Factory verdict | not shown | `PASS` / `REJECT` from the model's `qa_status_map`. `WARN · Re-test` when inconclusive. `ALERT · Outside model coverage` when OOD | not shown |

Mode B wording never says "blind", "identified" or "mystery". This is tested.
The mode can change only in stage 1, 2 or 8, with no touches pending.

Mode C plan (guidance only, no inference): ① squeeze the centre gently ·
② squeeze near one end · ③ slide the fingertips across the top crust ·
④ squeeze the opposite end · ⑤ squeeze the centre again, firmer.

---

## 4. Model identity and start-up refusal

`verify_showcase_model(path=models/bakery_tacnet_v2.npz)` raises
`ShowcaseModelError` with a clear message, and the showcase does not start, when:
the `.npz` is missing or unreadable, `<stem>_meta.json` is missing or not JSON,
`class_names` is empty or not unique, an `expected_sha256` does not match, or the
metadata `schema` is not one of the known tactile checkpoint schemas. There is no
bootstrap fallback. The verified `ModelIdentity` (name, architecture,
generation, SHA-256 prefix, classes, calibration evidence, OOD threshold
presence) is shown in stage 1 and on the reveal card.

---

## 5. Finger configuration and REPLAY labelling

- **Finger layout is detected, never assumed.** Live: `FingerConfiguration.from_board(finger_specs, n_pts_by_name)` from `_open_boards`. Replay: `load_recorded_fixture()` reads `finger_names` from `tests/fixtures/recorded_tactile/manifest.json` and checks them against the array's finger axis (every finger must have 85 taxels). There is no hardcoded finger tuple.
- **Layout code from the names:** Thumb/Index/Middle/Ring/Little → `T I M R L`. Known layouts get a profile name:

  | Code | Profile | Source in this repo |
  | :--- | :--- | :--- |
  | `IMRL` | Four-finger glove · Index, Middle, Ring, Little | `croissant_fresh_4f`, `croissant_stale_4f` (real) |
  | `TIMR` | Four-finger glove · Thumb, Index, Middle, Ring | `soft_bun_fresh_4f`, `white_bread_stale_4f` (real) |
  | `IM` | Two-finger glove · Index, Middle | live 2-finger glove; **no real 2-finger fixture yet** |

  Anything else shows `custom layout`. The label appears in the header, the health card and every dome title, e.g. `IMRL · 4 fingers · Index-Tip, Middle-Tip, Ring-Tip, Little-Tip · 85 taxels each`.
- **Derived views.** `load_recorded_fixture(..., fingers=("Index-Tip", "Middle-Tip"))` selects a strict subset of a 4-finger recording. The configuration then carries `derived_from`, the label ends in `· DERIVED`, every dome title says `DERIVED`, and the header and result card show `DERIVED 2-FINGER VIEW — Index-Tip, Middle-Tip selected from a 4-finger IMRL recording. Not real 2-finger hardware.` A derived view on a LIVE source is `NOT READY`.
- **Layout adapts.** One `Spatial3DView` per detected finger: 2 side by side, 4 as a 2 × 2 grid.
- **REPLAY is derived from the data source.** A replay session requires a `ReplaySource` / `ReplaySession`, and a live session refuses one; there is no flag in between. The provenance banner:
  - `REPLAY · RECORDED SESSION` — the fixture's SHA-256 matches the manifest and the manifest names the source episode
  - `REPLAY · SYNTHETIC FIXTURE — NOT A REAL RECORDING` — manifest declares `provenance: synthetic`
  - `REPLAY · PROVENANCE UNVERIFIED` — anything else (e.g. a checksum mismatch)
- During replay the banner is on the header, the result card (reveal and reset) and every view title (`· REPLAY`). The dataset's ground-truth label is never shown on screen (it would spoil Mode A and could be read as a prediction).

---

## 6. Reveal — outcome states (never forced)

| Outcome | Rule | Card headline | Class shown? |
| :--- | :--- | :--- | :--- |
| `CONFIDENT` | No gate abstention, not OOD, top probability ≥ 0.50 and top-2 margin ≥ 10 pp (the existing `challenge_runner.assess_prediction_confidence` rule) | Product + condition (Mode A/C), or "Freshness estimate: Fresh / Stale" for the declared product (Mode B) | Yes |
| `UNCERTAIN` | Gate says UNCERTAIN, or the confidence/margin rule fails after the last allowed touch, or (Mode B) the model gives the declared product < 50 % of its probability | `UNCERTAIN — no prediction made` with the reason in numbers | **No** — candidates are not listed |
| `OUT_OF_DISTRIBUTION` | Gate says OOD, or Mahalanobis distance > the model threshold | `NOT RECOGNISED — outside the model's training distribution` | **No** |
| `NOT_BREAD` | WS-A gate says NOT_BREAD | `NOT BREAD — the sample was rejected before classification` | **No** |
| `NO_MODEL_OUTPUT` | Inference not run or failed | `NO PREDICTION — model inference not run` | No |

`RevealCard` refuses to be constructed with a condition, a confidence text or a predicted product for any
non-CONFIDENT outcome, so a later formatter cannot leak one.

**Abstention gate (WS-A, consumed — not reimplemented).** Every touch's prediction goes through WS-A's
`challenge_runner.evaluate_bread_abstention(pred, peak_area_mm2=…)` (per-class OOD envelope + force-normalized
compliance + peak-force/area plausibility, PR #22 @ `79e4f6b`), called by `showcase_flow.evaluate_ws_a_gate` with
the same peak-area input the challenge runner uses (largest single-finger contact area). Verdict `NOT_BREAD` →
NOT BREAD card, `UNCERTAIN` → UNCERTAIN card, `BREAD` → the confidence/margin rule still applies; an unknown verdict
fails closed (UNCERTAIN). Only sanitized reason names (e.g. `class_ood`, `low_conf`, `narrow_margin` — never numeric
confidence `%` or margin `pp`) are printed on abstention cards. Across touches, a NOT_BREAD / OOD touch rejects the
sample; a single UNCERTAIN touch does not veto the fused result, which is re-assessed on the mean probabilities. If
WS-A's gate cannot be imported, the showcase fails closed (raises `ShowcaseError` and fails `--check-only`) rather
than silently falling back to a weaker rule. The one showcase-side rule is Mode B's declared-product check (below),
which only ever withholds.

**Mode B renormalisation.** The freshness decision is taken within the declared product's classes, but the
percentage shown is the model's raw class probability, never the renormalised one.

**Confidence label by evidence.** `Calibrated confidence N %` only when an ECE is recorded. `Model probability N %
(temperature-scaled; reliability not verified)` when only a temperature is recorded (the Gen 5 checkpoint). No
percentage for an uncalibrated model. The CONFIDENT card also shows the held-out accuracy that matches the mode and
layout (`joint_6class_acc` blind, `sku_conditioned_freshness_acc` for Mode B; for 2-finger live hardware,
`unseen_2f_metrics` is explicitly labelled as `from 4-finger recordings cropped to the 2 strongest fingertips — no real
2-finger hardware evaluation`, and withheld on DERIVED 2-finger replay views). For replays sourced from the `2026-12-28` / `2026-12-29` training
shifts, the cards state `training-shift recording; not a held-out evaluation`. The model card states **non-bread
rejection: not in model metadata** — the OOD limit was calibrated on unseen bread only.

Findings for WS-A (real model + real gate, real fixtures):
- Every 4-finger recording is classified correctly at 91–94 % and passes the gate.
- Some 2-finger subsets of the same recordings are confidently wrong under the global OOD limit alone (e.g.
  `soft_bun_fresh` Thumb+Index → white sandwich bread 90 %).
- The gate rejects real bread as NOT_BREAD on two derived Index/Middle views (`croissant_fresh` class_ood 11.34 > 9.25,
  `white_bread_stale` 17.67 > 9.42). The per-class envelopes may be too tight for 2-finger input.

---

## 7. Measured characteristics (stage 7) — measured quantities only

All values come from the recorded arrays of that touch. None comes from the model.

| Quantity | Definition |
| :--- | :--- |
| Peak normal force (N) | max over time of Σ fingers Fz |
| Peak tangential shear (N) | max over time of the per-finger \|Fxy\|, summed |
| Shear / normal at peak | \|Fxy\| ÷ Fz at the frame of peak total Fz |
| Peak contact area (mm²) and active taxels | max over time of Σ fingers contact area. Taxels with Fz > 0 at the peak frame |
| Peak pressure (kPa) | max per-taxel Fz ÷ taxel area |
| Centre of pressure (mm) | Fz-weighted taxel position per finger at the peak frame |
| Loading-phase force drops | `features.count_drops` on total Fz, **strictly on `0..argmax(fz)`** |
| Loading / release time (s) | onset → peak, and peak → contact end |
| Area retention on release | contact area at 50 % peak Fz on release ÷ area at 50 % peak Fz on loading |
| Finger imbalance | (max − min) ÷ Σ of the per-finger peak Fz |

Deliberately excluded: stiffness, compliance, spring-back and any "crust" or
"crumb" wording. The glove does not measure displacement, so those would be
inferences, not measurements.

---

## 8. Layout (Rerun blueprint)

```
┌────────── header: mode badge · REPLAY / DERIVED banner · subtitle · active finger layout ──────────┐
├── stage tracker (1–8) ──┬──────── 85-taxel domes (2 side by side | 4 as 2×2) ────────┬── result ───┤
│ touch progress + prompt │                                                            │             │
│ hardware health         ├── Fz / |Fxy| / area timeline ──┬── loading / release ──────┤ measured    │
│ model identity          │   (per finger, 8 s window)     │   total Fz vs area        │ table       │
└─────────────────────────┴────────────────────────────────┴───────────────────────────┴─────────────┘
```

Near-black canvas, the existing pressure ramp, loading teal, release amber; blueprint, selection and time panels
collapsed. The timeline breaks (no interpolated line) where a recording ends.

## 9. Running it

```bash
# Every replay scenario → .rrd, plus headless Rerun screenshots of the key stages
.venv/bin/python -m paxini_grip.showcase_rerun replay-suite \
    --out-dir data/ces_showcase_replays --screenshots docs/ces_showcase_screenshots
# One scenario
.venv/bin/python -m paxini_grip.showcase_rerun replay --scenario mode_a_imrl_croissant_fresh --out /tmp/a.rrd
rerun /tmp/a.rrd
# Live glove (opens the boards; never used by tests)
.venv/bin/python -m paxini_grip.showcase_rerun live --mode A
.venv/bin/python -m paxini_grip.showcase_rerun live --mode B --product croissant
```

Live keys: `c` zero-tare in free air (refused while touching) · `f` reveal with the touches so far · `m` measured characteristics · `r` reset · `a` switch to Mode A (before first touch) · `q` quit.

Replay scenarios (all real recordings, all real model outputs; nothing scripted):

| Scenario | Mode | Layout | Outcome |
| :--- | :-: | :--- | :--- |
| `mode_a_imrl_croissant_fresh` | A | IMRL | CONFIDENT · Croissant · Fresh (91 %) |
| `mode_a_timr_soft_bun_fresh` | A | TIMR | CONFIDENT · Soft Bun · Fresh |
| `mode_a_im_derived_croissant_stale` | A | IM, DERIVED from IMRL | CONFIDENT · Croissant · Stale |
| `mode_a_im_derived_croissant_fresh_gate_not_bread` | A | IM, DERIVED from IMRL | **NOT BREAD** — WS-A gate `class_ood` (11.34 > 9.25); real croissant, false rejection, no class or percentage shown |
| `mode_b_timr_white_bread_stale` | B (white sandwich bread) | TIMR | Freshness: Stale · REJECT |
| `mode_b_abstain_declared_soft_bun_on_white_bread` | B (operator declares soft bun) | TIMR | **UNCERTAIN** — touch does not match declared product; no freshness or percentage shown |
| `mode_c_imrl_multitouch_progress` | C | IMRL | 2 of 3 touches (only two different IMRL recordings exist) → no reveal |

Gaps between recordings carry no sensor data; only the stage clock advances.

## 10. Integration contract (for `feat/ces-showcase-wse-integration`)

- **One state machine** (`showcase_flow.ShowcaseSession`) and **one layout** (`showcase_rerun`). `showcase_runtime`
  should drop its own replay card (`format_replay_status_markdown`) and `assess_showcase_prediction`, which always print
  `Prediction:` / `Confidence:` — the P0 honesty defect.
- **Runtime keeps** model verification, glove detection, replay discovery and recovery. Hooks:
  `model_identity_from_runtime_bundle(VerifiedModelBundle)` re-verifies into a `ModelIdentity`;
  `touch_from_runtime_episode(ReplayEpisode)` wraps a runtime episode as a `TouchRecording`.
- **Single live loop & single replay driver** (`showcase_runtime.LiveShowcaseDriver` and
  `showcase_runtime.ReplayShowcaseDriver`): both drive `showcase_flow.ShowcaseSession`,
  `showcase_rerun.ShowcaseRerunView`, and `showcase_rerun.ShowcaseDirector` directly. `LiveShowcaseDriver`
  reuses `tactile_mapper._open_boards` / `_BoardWorker` and `challenge_runner._format_startup_summary_lines`
  without modifying any WS-A file, and wires Section 37 recovery handlers (disconnect/reconnect, viewer close,
  drift, incomplete release) into the live loop.
- **WS-A gate**: consumed through `evaluate_ws_a_gate_detail` (§6). No WS-A file is modified.
