# Final rig: 3D CAD model (OpenSCAD)

This is a parametric assembly model of the final design in [`docs/final_design.md`](../../docs/final_design.md). The design sheet is [`docs/final_design_sheet.md`](../../docs/final_design_sheet.md).
Units are mm. Z is up, and +Y is the front (towards the viewer).

## Files
| Path | What |
|---|---|
| `final_rig.scad` | Parametric source. It imports `../handheld_probe.stl` for the handheld probe (board 3) |
| `render_all.sh` | Rebuilds every render, the STL and both GLBs |
| `renders/*.png` | Labelled renders (≥ 1700 px on the short side) |
| `export/final_rig_assembly.stl` | Full phase-1 assembly as one STL (mm) |
| `export/final_rig.glb` | Coloured GLB, one named node and material per part (Y-up) |
| `export/final_rig_with_phase2.glb` | Same, plus the phase-2 camera, ring light and gripper as translucent blue-grey |
| `parts/*.stl` | One STL per part (intermediate files for the GLB) |
| `scripts/` | `annotate.py` (PIL callouts/dimensions), `project.py` (3D→pixel projection), one script per view, `make_glb.py` |

## Renders
| File | View |
|---|---|
| `renders/assembled_isometric.png` | Assembled isometric, all phase-1 parts labelled |
| `renders/front_dimensions.png` | Front view: overall height 326 mm, stroke 100 mm, 30 mm tip pitch, slice 25 mm, cap-to-platform gap 27 mm (25 + 2) |
| `renders/exploded_view.png` | Exploded assembly |
| `renders/press_head_closeup.png` | Press head, assembled + exploded: carriage, board 1, strip, VHB, 2 tips, caps, 30 mm pitch |
| `renders/top_layout.png` | Top view / layout of the base |
| `renders/phase2_optional.png` | Phase 2 (optional): camera + ring light on a 2nd 2020 upright, servo gripper |

## Parameters (`-D name=value`, put string values in quotes)
- `view`:
  - `"full"`: assembled rig with handheld and spare
  - `"phase2"`: adds the phase-2 items
  - `"exploded"`: exploded assembly
  - `"head"`: press-head close-up
  - `"head_exploded"`: exploded press head
- `part`: `"all"` or one part: `feet`, `base_plate`, `upright`, `slide_module`, `carriage`, `home_switch`, `al_strip`, `vhb`, `fingertips`, `caps`, `board1`, `fpc`, `platform`, `bread`, `electronics`, `psu`, `estop`, `usb_hub`, `handheld`, `spare_board2`, `phase2_camera`, `phase2_gripper`.
- `show_phase2`: `true` adds the phase-2 items to the full/exploded views.
- `carriage_drop`: lowers the carriage from the parked position, in mm.

Example: `openscad -D 'view="head"' -o head.png --imgsize=1800,1400 final_rig.scad`

## Dimensions
From the design:
- Base plate 200 × 200 × 6, on two 200 mm 2020 feet (the base top is at z = 26).
- 300 mm 2020 upright at the rear.
- Slide stroke 100 mm.
- Aluminium strip 100 × 20 × 3, cantilevered forward.
- 3M VHB 2.3 mm.
- Tip pitch 30 mm.
- Bread slice 25 mm. Park gap 2 mm, so the cap-to-platform gap is 27 mm.

**ASSUMED (measure the real parts):**
- Fingertip 15.4 × 20.4 × 9 mm (S2015 envelope; Claude guessed 27 × 16 × 13), to-measure.
- Board 42 × 42 × 9 mm.
- Caps Ø 15 × 1.5 mm.
- Slide module 60 × 28 × 200 mm, carriage 50 × 14 × 60 mm, NEMA17 42.3 mm.
- Platform 130 × 100 × 8 mm.
- PSU, electronics, E-stop and hub envelopes.
- Phase-2 camera, ring light and gripper.

## Envelope
- Rig alone: 200 × 200 × 326 mm.
- With the handheld and spare beside it: about 365 × 265 × 326 mm.
- Phase 2 reaches z = 476 mm.

## Notes
- OpenSCAD reports "may not be a valid 2-manifold" for the STL because of the imported handheld-probe mesh. The assembly is fine for viewing. Repair it in your slicer if you need to print a part.
- The GLB stores one PBR material per part, so the colours show in Windows 3D Viewer, macOS Preview, and the three.js, Babylon and `<model-viewer>` web viewers.
