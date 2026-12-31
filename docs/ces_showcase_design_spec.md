# CES Showcase — UX Design Spec (WS-E, PAXINI-CES-ML-001)

Scope: the audience-facing CES demonstration flow. It is built entirely in Rerun
(`rerun-sdk`), in dedicated modules that do not touch the live challenge runner:

| Module | Role |
| :--- | :--- |
| `paxini_grip/showcase_flow.py` | 8-stage state machine, 3 demo modes, hardware health, finger configuration, model identity check, honest reveal (UNCERTAIN / OUT OF DISTRIBUTION), measured characteristics, replay sources |
| `paxini_grip/showcase_rerun.py` | Rerun blueprint (adapts to 2 or 4 fingers), HUD markdown cards, 85-taxel dome logging, contact timeline, loading/release curves, `.rrd` replay recording |
| `tests/test_showcase_flow.py` | Stage transitions, modes, honesty rules, REPLAY labelling, blueprint/markdown generation from fixture data |

The showcase never opens a serial port itself. Live operation takes the finger
configuration that `tactile_mapper._open_boards` already returns. Replay reads
fixture files by path.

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
| **5 · Another informative touch** | Touch progress `n / min (max)` and a guidance prompt for the next touch (Mode C plan, or a "different spot" retry when the result is inconclusive). | The mode's minimum is not reached, or the result is UNCERTAIN/OOD with touches left | `contact_onset()` |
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

- **Finger configuration is detected, never assumed.** `FingerConfiguration.from_board(finger_specs, n_pts_by_name)` covers live operation. `FingerConfiguration.from_replay(meta, taxels_shape)` covers replay: `finger_names` from the metadata must agree with the array's finger axis, and every finger must report 85 taxels, or loading fails. The label appears in the header, the health card and every dome title:
  `2 fingers · Index-Tip, Middle-Tip · 85 taxels each` / `4 fingers · Thumb-Tip, Index-Tip, Middle-Tip, Little-Tip · 85 taxels each`.
  A known layout also gets a profile name ("Two-finger glove", "Four-sensor glove").
- **Layout adapts.** The dome row has one `Spatial3DView` per detected finger. 2 fingers are shown side by side. 4 fingers are shown as a 2 × 2 grid, so dome size stays readable.
- **REPLAY is derived from the data source.** A `ReplaySource` always sets `replay = True`, and there is no override. The provenance is shown verbatim:
  - `REPLAY · RECORDED SESSION` — fixture metadata declares a real recording
  - `REPLAY · SYNTHETIC FIXTURE — NOT A REAL RECORDING` — metadata declares `provenance: synthetic`
  - `REPLAY · PROVENANCE UNVERIFIED` — anything else
- During replay, the banner is the first line of the header card, of the reveal card and of the reset card, and every view title gets the suffix `· REPLAY`.

---

## 6. Reveal — outcome states (never forced)

| Outcome | Rule | Card headline | Class shown? |
| :--- | :--- | :--- | :--- |
| `CONFIDENT` | Not OOD, top probability ≥ 0.50, and top-2 margin ≥ 10 pp | Product + condition (Mode A/C), or "Freshness: Fresh / Stale" for the declared product (Mode B) | Yes |
| `UNCERTAIN` | Not OOD, and either threshold fails after the last allowed touch | `UNCERTAIN — no prediction made`, listing the top-2 candidates with probabilities as "candidates, not a prediction" | No single answer |
| `OUT_OF_DISTRIBUTION` | Mahalanobis distance > the model threshold (all touches, or the mean distance) | `NOT RECOGNISED — outside the model's training distribution` | **No** |
| `NO_MODEL_OUTPUT` | No inference was supplied for this touch (e.g. a replay with inference disabled) | `NO PREDICTION — model inference not run` | No |

The confidence label depends on the evidence in the model metadata:
`Calibrated confidence N %` only when a reliability metric (`ece`) is recorded.
`Model probability N % (temperature-scaled; reliability not verified)` when only a
temperature is recorded. No percentage at all for an uncalibrated model. The
current Gen 5 checkpoint gets the middle label.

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
┌───────────────────────────── header: mode badge · REPLAY banner · finger configuration ─────────────────────────────┐
├── stage tracker (1–8) ──┬──────────── 85-taxel domes (2 side-by-side | 4 as 2×2) ────────────┬── reveal card ───────┤
│ health badge            │                                                                    │ measured             │
│ model identity          ├──────── contact timeline: Fz · |Fxy| · area per finger ────────────┤ characteristics      │
│ touch progress + prompt ├──────── loading (teal) / release (amber): Fz vs contact area ──────┤                      │
└─────────────────────────┴────────────────────────────────────────────────────────────────────┴──────────────────────┘
```

Palette: near-black canvas `(16, 18, 22)`, the existing pressure ramp (teal → amber
→ coral), loading teal `(68, 206, 188)`, release amber `(245, 180, 72)`. Text cards
use plain markdown with code-span badges and no emoji. Status words (`READY`,
`REPLAY`, `UNCERTAIN`) are uppercase. Blueprint and selection panels are collapsed.

## 9. Integration notes for the runtime module

- Feed `ShowcaseSession` from the live loop: `contact_onset` on the first `is_fingertip_contact` frame, then `contact_release(TouchRecording)` at contact end, then `analyse(model_output_from_prediction(model.predict(...)))`.
- Use `ShowcaseRerunView.render(session.snapshot())` after every transition, and `log_frame()` at sensor rate.
- `record_replay_rrd(fixture, out.rrd, mode=…, predictor=…)` writes an `.rrd` from a fixture without a display or serial port. With `predictor=None`, the reveal shows `NO PREDICTION — model inference not run`.
