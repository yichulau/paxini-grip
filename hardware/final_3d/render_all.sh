#!/usr/bin/env bash
# Rebuild all renders and exports of the FINAL rig. Run from hardware/final_3d/.
# Needs: openscad (2021.01), python3 with Pillow, numpy, scipy, trimesh.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
mkdir -p renders export parts
r() { openscad "$@" --colorscheme=Tomorrow; }
r -D 'view="full"'     -o renders/_iso_raw.png   --imgsize=2400,1800 --camera=0,0,150,62,0,165,1250 final_rig.scad
r -D 'view="full"'     -o renders/_front_raw.png --imgsize=2400,1800 --camera=0,0,165,90,0,180,880 --projection=o final_rig.scad
r -D 'view="exploded"' -o renders/_expl_raw.png  --imgsize=2400,1800 --camera=0,0,150,64,0,150,1500 final_rig.scad
r -D 'view="head"'     -o renders/_head_raw.png  --imgsize=1800,1400 --camera=0,15,68,80,0,160,300 final_rig.scad
r -D 'view="head_exploded"' -o renders/_headx_raw.png --imgsize=1800,1400 --camera=0,20,90,72,0,150,480 final_rig.scad
r -D 'view="phase2"'   -o renders/_p2_raw.png    --imgsize=2400,1800 --camera=0,0,240,64,0,150,1700 final_rig.scad
r -D 'view="full"'     -o renders/_top_raw.png   --imgsize=2400,1800 --camera=0,-10,0,0,0,180,1100 --projection=o final_rig.scad
mkdir -p /tmp/r
for s in iso front exploded head phase2 top; do (cd scripts && $PY $s.py); done
# STL of the full phase-1 assembly
openscad -D 'view="full"' -o export/final_rig_assembly.stl final_rig.scad
# one STL per part -> coloured GLB
for p in feet base_plate upright slide_module carriage home_switch al_strip vhb fingertips caps board1 fpc platform bread electronics psu estop usb_hub handheld spare_board2 phase2_camera phase2_gripper; do
  v=full; case $p in phase2*) v=phase2;; esac
  openscad -D "view=\"$v\"" -D "part=\"$p\"" -o parts/$p.stl final_rig.scad
done
$PY scripts/make_glb.py
echo done
