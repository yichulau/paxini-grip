"""Merge per-part STL exports into coloured GLB files (no networkx needed).
GLB is Y-up: rotate Z-up CAD coordinates by -90 deg about X."""
import os, sys
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "export")

# part -> (rgba 0-255, display name)
COLORS = {
    "feet":        ((176, 181, 186, 255), "Two 2020 feet 200 mm"),
    "base_plate":  ((84, 89, 97, 255),    "Base plate 200x200x6"),
    "upright":     ((176, 181, 186, 255), "2020 upright 300 mm"),
    "slide_module":((196, 199, 204, 255), "NEMA17 + T8 slide module"),
    "carriage":    ((140, 145, 153, 255), "Carriage"),
    "home_switch": ((90, 92, 96, 255),    "Home switch (optional)"),
    "al_strip":    ((214, 217, 222, 255), "Aluminium strip 100x20x3"),
    "vhb":         ((204, 199, 179, 255), "3M VHB 2.3 mm"),
    "fingertips":  ((30, 30, 33, 255),    "2 GEN4 fingertips"),
    "caps":        ((237, 237, 224, 255), "Food-safe silicone caps"),
    "board1":      ((20, 20, 22, 255),    "Board 1: GEN4 PXSR-STDOTO4B"),
    "fpc":         ((217, 140, 38, 255),  "FPC ribbons"),
    "platform":    ((242, 240, 224, 255), "Food-safe cutting-board platform"),
    "bread":       ((214, 168, 102, 255), "Bread slice 25 mm"),
    "electronics": ((13, 64, 140, 255),   "ESP32 + TMC2209 expansion board"),
    "psu":         ((179, 181, 186, 255), "12 V PSU"),
    "estop":       ((217, 60, 30, 255),   "E-stop"),
    "usb_hub":     ((51, 51, 56, 255),    "4-port USB hub"),
    "handheld":    ((242, 140, 38, 255),  "Handheld baker probe (board 3)"),
    "spare_board2":((20, 20, 22, 255),    "Spare: board 2 + 2 tips"),
    "phase2_camera": ((115, 158, 217, 110), "Phase 2: camera + ring light (optional)"),
    "phase2_gripper":((115, 158, 217, 110), "Phase 2: servo gripper (optional)"),
}
PHASE1 = [p for p in COLORS if not p.startswith("phase2")]

def zup_to_yup():
    return trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])

def build(names, path):
    scene = trimesh.Scene()
    for n in names:
        f = os.path.join(PARTS, n + ".stl")
        m = trimesh.load(f, force="mesh")
        rgba, label = COLORS[n]
        # PBR material per part so every glTF viewer shows the colours
        mat = trimesh.visual.material.PBRMaterial(name=n, baseColorFactor=[c / 255.0 for c in rgba],
                                                  alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE",
                                                  metallicFactor=0.0, roughnessFactor=0.7)
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        m.apply_transform(zup_to_yup())
        scene.add_geometry(m, node_name=n, geom_name=n)
    data = scene.export(file_type="glb")
    with open(path, "wb") as fh:
        fh.write(data)
    print(path, len(data), "bytes", len(names), "parts")

build(PHASE1, os.path.join(OUT, "final_rig.glb"))
build(list(COLORS), os.path.join(OUT, "final_rig_with_phase2.glb"))
