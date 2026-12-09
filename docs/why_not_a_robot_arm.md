# Do we need a robot arm (e.g. Seeed SO-ARM101)?

**No — not for this demo.** The job is a **compact texture-analyzer station**: controlled vertical compression (and a short retract for stickiness) onto bread/dough, with three Paxini GEN4 fingertips reading force and pressure maps. That is a single Z axis, not 6-DOF pick-and-place.

## What the station must do
| Need | Station (this design) | Robot arm |
|---|---|---|
| AACC-style firmness (25 % of 25 mm → 6.25 mm @ 1.7 mm/s) | Lead screw → accurate depth/speed | Possible but worse stiffness/backlash for mm-scale texture work |
| Stickiness pull-off (0.5 mm/s retract, peak tensile Fz) | Native on Z | Extra calibration; arm compliance muddies force |
| 3-fingertip grip/squeeze + taxel maps | Probe head on Z | Needs a custom gripper anyway |
| Pass/fail QA dashboard | PC + ESP32 | Same, plus arm stack |
| Industrial, low-cost, 1-week build | ¥320–580 parts | Arm alone ≈ $190–300+ |

## Cost comparison (estimates, Dec 2026)

| Option | What you get | Est. price | Link |
|---|---|---|---|
| **This press (quick kit)** | Extrusion frame, NEMA17+T8 slide, ESP32, TMC2209, probe head, USB hub | **¥ 320–580** (~US $45–80) excl. Paxini sensors | `hardware/shopping_list.md` |
| Seeed **SO-ARM101 Pro servo motor kit** | Motors/cables for LeRobot arm; print your own structure | **US $189–249.90** (~¥ 1,400–1,800) | https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html |
| Seeed **SO-ARM101 assembled kit** | Pre-built leader+follower, camera on assembled SKU | **US $299** (~¥ 2,200) | https://www.seeedstudio.com/SO-101-Assembled-Kit-Pro-p-6691.html |
| Taobao SO-ARM101 Pro assembled (example listing) | Assembled arm variant | **≈ ¥ 999** (listing; verify config) | Taobao search `SO-ARM101` |

The arm is **3–7× the cost of the whole press**, before you still design a fingertip mount, force-safe speeds, and a work cell. Payload is ~500 g — fine for bread, but the arm is built for imitation-learning demos, not metrology-style compression.

## When an arm *is* worth it (optional stretch)
* Pick-and-place of samples onto the station.
* Teleop / LeRobot data collection with tactile fingertips on a gripper.
* If you go there later: keep **this Z-station for measurement**, and use the arm only to load/unload. Do not replace the lead-screw press with the arm for firmness/stickiness numbers.

## Recommendation
Build the **aluminium extrusion + motorised vertical slide** texture analyzer described in `hardware/mechanical.md`. Skip the arm for Dec 20.
