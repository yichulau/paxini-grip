from annotate import Annot
cam = (0, 0, 240, 64, 0, 150, 1700)
a = Annot("../renders/_p2_raw.png", cam, pad=(0, 0, 0, 40))
a.title("Phase 2 (optional, translucent blue): camera + ring light, gripper",
        "Phase 2 is planned for 13–20 Dec, only after phase 1 works. It is not needed for fresh / 1-day / 2-day classification.")
a.callout((88, -88, 330), (60, 520), "2nd 2020 upright\n(rear-right)", size=28)
a.callout((88, -50, 445), (60, 260), "2020 arms:\nrear → forward → inward", size=28)
a.callout((0, 30, 420), (1750, 200), "1080p UVC camera\nlooking down at the bread", size=28)
a.callout((66, 44.8, 405), (1750, 420), "LED ring light\naround the lens", size=28)
a.callout((-70, 31, 60), (1750, 1050), "Servo parallel-jaw gripper\n(squeeze demo, board 2 tips)", size=28)
a.callout((0, -61, 290), (1750, 760), "Phase-1 press\n(parked at home for photos)", size=28)
a.footer("Phase-2 items are drawn translucent blue-grey to separate them from the phase-1 rig. Sizes are ASSUMED (camera, ring light Ø ~140 mm, gripper kit).", size=22)
a.save("../renders/phase2_optional.png")
