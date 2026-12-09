from annotate import Annot
cam = (0, 0, 150, 62, 0, 165, 1250)
a = Annot("../renders/_iso_raw.png", cam, pad=(0, 0, 0, 520))
a.title("Paxini-Grip: FINAL bread QA rig, assembled (isometric)",
        "Phase 1: ESP32 + TMC2209 slide press, 2 GEN4 tips on VHB under an aluminium strip  ·  handheld probe (board 3) and spare board 2 beside the rig")
L = 40
a.callout((0, -85, 326), (L, 150), "2020 upright, 300 mm", size=30)
a.callout((36, -61, 262), (L, 330), "Home switch (optional, top of travel)\nZERO + calibrate-platform works without it", size=28)
a.callout((920, 1142), (L, 800), "12 V 5 A PSU (rear-left)", size=30, pixel=True)
a.callout((76, 79, 78), (L, 1080), "E-stop, 22 mm mushroom\n(cuts 12 V to the driver)", size=28)
a.callout((156, 60, 22), (L, 1400), "Handheld baker probe (board 3)\n2 GEN4 tips at 22 mm pitch, USB to PC", size=28)
R = 2360
a.callout((0, -61, 300), (R, 150), "NEMA17 motor + coupling\n(top of slide module)", size=28, align="right")
a.callout((28, -45, 200), (R, 420), "NEMA17 + T8 lead-screw slide module\n100 mm stroke, upright on the post*", size=28, align="right")
a.callout((1374, 1117), (R, 720), "ESP32 + TMC2209 on expansion board\n(rear-right, not on the carriage)", size=28, align="right", pixel=True)
a.callout((-150, 0, 9), (R, 960), "Spare: board 2 + 2 tips\n(4-tip strip or gripper later)", size=28, align="right")
a.callout((-80, 70, 34), (R, 1160), "4-port powered USB hub", size=28, align="right")
a.callout((-98, 98, 23), (R, 1400), "Base plate 200 × 200 × 6 mm\non two 2020 feet (200 mm)", size=28, align="right")
y1, y2 = 1850, 2010
a.callout((156, 5, 24), (300, y1), "Handheld: 2 tips at the nose\n(board 3 inside)", size=26, align="center")
a.callout((-15, 56, 66), (900, y1), "2 GEN4 fingertips* on 3M VHB\n30 mm pitch + silicone caps", size=26, align="center")
a.callout((9, 66, 76.8), (1600, y1), "Aluminium strip 100 × 20 × 3 mm\nbolted to the carriage", size=26, align="center")
a.callout((-25, 80, 50), (600, y2), "Bread slice 25 mm\non food-safe platform", size=26, align="center")
a.callout((0, 30, 86), (1300, y2), "Board 1: GEN4 PXSR-STDOTO4B*\non top of the strip", size=26, align="center")
a.footer("* ASSUMED dimensions: slide-module envelope, fingertip 15.4 × 20.4 × 9 mm (S2015; Claude guessed 27 × 16 × 13), board 42 × 42 × 9 mm: measure the real parts.\nPhase-2 camera + gripper: see phase2_optional.png.   Simulation-based design: experiments/design_comparison/", size=22)
a.save("../renders/assembled_isometric.png")
