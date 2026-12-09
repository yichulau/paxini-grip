import numpy as np
from PIL import Image, ImageDraw
from annotate import Annot, font
from project import project

def trim_box(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im).astype(int); bg = arr[3, 3]
    m = np.abs(arr - bg).sum(2) > 25
    ys, xs = np.where(m)
    return [int(v) for v in (max(0, xs.min() - 10), max(0, ys.min() - 10), min(im.size[0], xs.max() + 10), min(im.size[1], ys.max() + 10))], im

(ax0, ay0, ax1, ay1), A = trim_box("../renders/_head_raw.png")
(bx0, by0, bx1, by1), B = trim_box("../renders/_headx_raw.png")
ta = A.crop((ax0, ay0, ax1, ay1)); tb = B.crop((bx0, by0, bx1, by1))
gap = 140; top = 230; bottom = 420
hm = max(ta.size[1], tb.size[1])
H = top + hm + bottom
W = 420 + ta.size[0] + gap + tb.size[0] + 420
canvas = Image.new("RGB", (W, H), A.getpixel((3, 3)))
pa = (420, top + (hm - ta.size[1]) // 2)
pb = (420 + ta.size[0] + gap, top + (hm - tb.size[1]) // 2)
canvas.paste(ta, pa); canvas.paste(tb, pb)
canvas.save("/tmp/r/head_comp.png")

an = Annot("/tmp/r/head_comp.png", (0, 0, 0, 0, 0, 0, 1))  # dummy cam; we use pixel anchors
an.k = W / 2200
ca = (0, 15, 68, 80, 0, 160, 300)   # assembled camera, 1800x1400
cb = (0, 20, 90, 72, 0, 150, 480)   # exploded camera, 1800x1400
def PA(p):
    x, y = project(p, ca, 1800, 1400); return (x - ax0 + pa[0], y - ay0 + pa[1])
def PB(p):
    x, y = project(p, cb, 1800, 1400); return (x - bx0 + pb[0], y - by0 + pb[1])

an.title("Press head close-up: VHB-on-aluminium-strip mount",
         "Left: assembled  ·  Right: exploded (board 1 → aluminium strip → VHB → 2 GEN4 tips → silicone caps).   FPC ribbons run from the tips to board 1.")
# panel captions
an.label((pa[0] + ta.size[0] / 2, top + hm + 120), "Assembled", size=34, bold=True, align="center", box=False)
an.label((pb[0] + tb.size[0] / 2, top + hm + 120), "Exploded", size=34, bold=True, align="center", box=False)

# assembled labels
an.callout(PA((-25, -40, 80)), (40, 330), "Carriage\nfront plate", size=28, pixel=True)
an.callout(PA((0, 37, 86)), (40, 560), "Board 1\nGEN4 PXSR-STDOTO4B*", size=28, pixel=True)
an.callout(PA((15, 66, 75)), (40, 800), "Aluminium strip\n100 × 20 × 3 mm", size=28, pixel=True)
an.callout(PA((-22, 50, 72.6)), (40, 1040), "3M VHB 2.3 mm\n(between strip and tips)", size=28, pixel=True)
an.callout(PA((22, 55, 66)), (pb[0] - 330, 950), "2 GEN4 tips*\npads down", size=28, pixel=True)
an.callout(PA((15, 55, 61.5)), (40, 1300), "Food-safe\nsilicone caps", size=28, pixel=True)
# exploded labels on right
R = W - 40
an.callout(PB((0, 37, 165)), (R, 260), "Board 1 (GEN4)*", size=28, align="right", pixel=True)
an.callout(PB((10, 30, 132)), (R, 460), "Aluminium strip\n100 × 20 × 3 mm", size=28, align="right", pixel=True)
an.callout(PB((19, 80, 130)), (R, 660), "FPC ribbons\ntips → board 1", size=28, align="right", pixel=True)
an.callout(PB((22, 45, 98)), (R, 860), "3M VHB tape 2.3 mm\n(one pad per tip)", size=28, align="right", pixel=True)
an.callout(PB((22, 45, 60)), (R, 1060), "2 GEN4 fingertips*\n15.4 × 20.4 × 9 mm", size=28, align="right", pixel=True)
an.callout(PB((15, 45, 28)), (R, 1260), "Food-safe silicone caps\n~15 mm", size=28, align="right", pixel=True)
an.callout(PB((-5, -33, 60)), (pb[0] - 300, 420), "Carriage\nfront plate", size=28, pixel=True)
# pitch dimension on assembled: between tip centres
an.dim(PA((-15, 55, 62.5)), PA((15, 55, 62.5)), "30 mm tip pitch", offset=(0, 230), size=28, pixel=True)
an.footer("* ASSUMED dimensions: fingertip 15.4 × 20.4 × 9 mm (S2015 envelope; Claude guessed 27 × 16 × 13 mm), board 42 × 42 × 9 mm, caps ~15 mm.\nTip pitch 30 mm (left-right).  Simulation: VHB vs rigid mount changed accuracy by ≤ 1 pp, so Claude's tape mount is kept.", size=22)
an.save("../renders/press_head_closeup.png")
print(W, H)
