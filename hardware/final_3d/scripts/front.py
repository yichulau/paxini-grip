from annotate import Annot
cam = (0, 0, 165, 90, 0, 180, 880)
a = Annot("../renders/_front_raw.png", cam, ortho=True, pad=(420, 120, 420, 160))
a.title("Paxini-Grip FINAL rig: front view with key dimensions", "Parked position: caps 2 mm above a 25 mm slice  ·  dimensions in mm")
a.dim((150, 100, 0), (150, 100, 326), "Overall height\n326 mm", offset=(-330, 0), size=30, text_shift=(-150, -60))
a.dim((-70, -40, 80), (-70, -40, 180), "Stroke 100 mm\n(slide travel)", offset=(360, 0), size=28, text_shift=(175, -60))
# tip pitch: dimension line below the base plate, extension lines from the two tips down
a.dim((-15, 68, 86), (15, 68, 86), "30 mm tip pitch", offset=(0, -110), size=28, text_shift=(0, -70))
a.dim((-47.5, 87, 34), (-47.5, 87, 59), "Slice\n25 mm", offset=(-330, 0), size=28, text_shift=(-95, -55), outside=True)
a.dim((47.5, 90, 61), (47.5, 90, 34), "Cap-to-platform gap 27 mm\n= 25 slice + 2 park", offset=(420, 0), size=28, text_shift=(300, -55), outside=True)
a.footer("* Slide module, fingertip and board sizes are ASSUMED envelopes (tip 15.4 × 20.4 × 9 mm; Claude guessed 27 × 16 × 13).\nHandheld (left) and spare board 2 (right) rest on the table beside the raised base. Front view is mirrored left-right relative to the isometric.", size=22)
a.save("../renders/front_dimensions.png")
