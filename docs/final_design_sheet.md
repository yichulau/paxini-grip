# Final design sheet: Paxini-Grip bread QA rig

*This is a simulation-based design (see `experiments/design_comparison/`). No hardware has been tested yet. Every number is a model prediction, to be checked on Fri 11 Dec.*

## The design
An upright NEMA17 + T8 lead-screw slide module (100 mm stroke) is bolted to a 300 mm 2020 post on a 200 × 200 × 6 mm base plate. Its carriage holds a 100 × 20 × 3 mm aluminium strip that reaches forward over a food-safe cutting board. **Two GEN4 fingertips** are stuck pad-down to the underside of the strip with 3M VHB tape, at **30 mm pitch**, and each tip wears a food-safe silicone cap. **Board 1** (the GEN4 high-speed board PXSR-STDOTO4B) sits on top of the strip, so the FPC ribbons are short. The slide is driven by an **ESP32 + TMC2209** on an expansion board, powered from a 12 V PSU through an E-stop. A home switch at the top of travel is optional. The handheld baker probe (board 3) sits beside the rig for field data. Board 2 is a spare, which can become a 4-tip strip or the phase-2 gripper. The phase-2 camera, ring light and gripper are optional and are drawn translucent blue-grey in the 3D views.

## Board / tip allocation
| Board | Role | Tips |
|---|---|---|
| **1** | Press head on the strip | 2 GEN4 tips, pads down, 30 mm pitch |
| **2** | Spare / second press pair (4-tip strip later), or phase-2 servo gripper | 2 spare tips |
| **3** | Handheld baker probe (printed shell, USB to laptop) | 2 tips at the nose |

## Test motion (AACC 74-09 style preset `AACC`)
1. **Touch-off:** lower the tips onto the slice and find the contact point by fitting the force curve (0.1 N threshold as fallback).
2. **Park** 2 mm above the slice surface.
3. **Press** to **25 % of the measured thickness** (6.25 mm on a 25 mm slice) at **1.7 mm/s**, then return.
4. Do **2 presses per sample**, at different spots. Firmness = force at 25 % strain, measured from the fitted contact point.

## Simulation headline
| Config | Fresh / 1-day / 2-day accuracy | Test-retest CV | False pass/fail |
|---|---|---|---|
| **Final design** | **97.9 %** | 4.2 % | 3.9 % |
| Claude's rig | 82.4 % | 24.6 % | 17.9 % |
| ZK-SMC02 fallback (best-practice analysis + slicing guide) | 97.1 % | 4.6 % | 4.2 % |

The ZK-SMC02 with good analysis is an acceptable fallback if it has already been bought.

## Phase 1 shopping list (press + handheld): **≈ ¥369–700** (Taobao estimate, ±30 %)
Slide module, ESP32, TMC2209 + expansion board, 12 V 5 A PSU, E-stop, microswitches, 2020 extrusion + brackets, base plate 200 × 200 × 6, aluminium flat bar 3 × 20, 3M VHB, food-safe silicone caps, cutting board, wire and screws, 4-port USB hub, handheld shell print + inserts + USB cable. Paxini supplies the 3 boards and 6 tips.
Details: [`hardware/shopping_list_final.md`](../hardware/shopping_list_final.md) · [`hardware/bom_final.csv`](../hardware/bom_final.csv) · rationale: [`docs/final_design.md`](final_design.md)

## 3D model and renders
Source: [`hardware/final_3d/final_rig.scad`](../hardware/final_3d/final_rig.scad) (parametric OpenSCAD; how to rebuild it is in [`hardware/final_3d/README.md`](../hardware/final_3d/README.md)).

| View | File |
|---|---|
| Assembled isometric | [assembled_isometric.png](../hardware/final_3d/renders/assembled_isometric.png) |
| Front view with key dimensions | [front_dimensions.png](../hardware/final_3d/renders/front_dimensions.png) |
| Exploded view | [exploded_view.png](../hardware/final_3d/renders/exploded_view.png) |
| Press-head close-up (assembled + exploded, with 30 mm pitch) | [press_head_closeup.png](../hardware/final_3d/renders/press_head_closeup.png) |
| Top view / layout | [top_layout.png](../hardware/final_3d/renders/top_layout.png) |
| Phase 2 optional (camera, ring light, gripper) | [phase2_optional.png](../hardware/final_3d/renders/phase2_optional.png) |
| STL, full phase-1 assembly | [final_rig_assembly.stl](../hardware/final_3d/export/final_rig_assembly.stl) |
| GLB, coloured, one node per part (rotate in any 3D viewer) | [final_rig.glb](../hardware/final_3d/export/final_rig.glb) |
| GLB including phase 2 (translucent) | [final_rig_with_phase2.glb](../hardware/final_3d/export/final_rig_with_phase2.glb) |

**Overall envelope**
- Rig alone (base to the top of the upright): 200 × 200 × 326 mm.
- With the handheld probe and spare board 2 on the table beside it: about 365 × 265 × 326 mm.
- With phase 2: height 476 mm, depth about 213 mm.

**Assumed dimensions (measure the real parts):**
- Fingertip 15.4 × 20.4 × 9 mm (S2015 envelope; Claude guessed 27 × 16 × 13 mm), to-measure.
- Board 42 × 42 × 9 mm.
- Silicone caps Ø ~15 mm.
- Slide-module envelope 60 × 28 × 200 mm, and carriage 50 × 14 × 60 mm.
- Platform 130 × 100 × 8 mm.
- PSU, electronics, E-stop and hub envelopes.
- Phase-2 camera, ring light and gripper.
