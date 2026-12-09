"""2D annotation helpers for OpenSCAD renders: callouts with leader lines, dimension lines, title."""
import math
from PIL import Image, ImageDraw, ImageFont
from project import project, ortho_project

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INK = (30, 34, 40)
LEAD = (60, 66, 76)
DIM = (20, 70, 140)

def font(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)

class Annot:
    def __init__(self, png, cam, ortho=False, scale=1.0, pad=(0, 0, 0, 0)):
        """pad = (left, top, right, bottom) extra canvas in px for labels."""
        im = Image.open(png).convert("RGB")
        self.pad = pad
        if any(pad):
            W, H = im.size
            c = Image.new("RGB", (W + pad[0] + pad[2], H + pad[1] + pad[3]), im.getpixel((3, 3)))
            c.paste(im, (pad[0], pad[1]))
            im = c
        self.im = im
        self.d = ImageDraw.Draw(self.im)
        self.W, self.H = self.im.size
        self.cam = cam
        self.ortho = ortho
        self.k = (self.W - self.pad[0] - self.pad[2]) / 2000  # label scale relative to 2000 px width

    def P(self, p):
        f = ortho_project if self.ortho else project
        W0 = self.W - self.pad[0] - self.pad[2]; H0 = self.H - self.pad[1] - self.pad[3]
        x, y = f(p, self.cam, W0, H0)
        return float(x) + self.pad[0], float(y) + self.pad[1]

    def text_size(self, s, f):
        b = self.d.multiline_textbbox((0, 0), s, font=f, spacing=4)
        return b[2] - b[0], b[3] - b[1]

    def callout(self, anchor, label_xy, text, size=30, bold=False, align="left", dot=True, color=INK, pixel=False):
        """anchor: 3D point (or pixel if pixel=True); label_xy: pixel of the label box
        (top-left if align left, top-right if right)."""
        f = font(int(size * self.k), bold)
        ax, ay = (anchor[0] + self.pad[0], anchor[1] + self.pad[1]) if pixel else self.P(anchor)
        w, h = self.text_size(text, f)
        pad = 8 * self.k
        lx, ly = label_xy
        if align == "right":
            x0, x1 = lx - w - 2 * pad, lx
        elif align == "center":
            x0, x1 = lx - w / 2 - pad, lx + w / 2 + pad
        else:
            x0, x1 = lx, lx + w + 2 * pad
        y0, y1 = ly, ly + h + 2 * pad
        # leader end: nearest point on label box edge
        cx = min(max(ax, x0), x1); cy = min(max(ay, y0), y1)
        if x0 <= ax <= x1 and y0 <= ay <= y1:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        else:
            # choose edge midpoints candidates
            cands = [((x0), (y0 + y1) / 2), ((x1), (y0 + y1) / 2), ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)]
            cx, cy = min(cands, key=lambda c: (c[0] - ax) ** 2 + (c[1] - ay) ** 2)
        self.d.line([(cx, cy), (ax, ay)], fill=LEAD, width=max(2, int(3 * self.k)))
        if dot:
            r = 6 * self.k
            self.d.ellipse([ax - r, ay - r, ax + r, ay + r], fill=(200, 40, 40), outline="white", width=2)
        self.d.rounded_rectangle([x0, y0, x1, y1], radius=8 * self.k, fill=(255, 255, 255), outline=LEAD, width=max(2, int(2 * self.k)))
        self.d.multiline_text((x0 + pad, y0 + pad - 2 * self.k), text, font=f, fill=color, spacing=4)
        return (x0, y0, x1, y1)

    def label(self, xy, text, size=30, bold=False, align="left", color=INK, box=True):
        f = font(int(size * self.k), bold)
        w, h = self.text_size(text, f)
        pad = 8 * self.k
        lx, ly = xy
        if align == "right":
            x0 = lx - w - 2 * pad
        elif align == "center":
            x0 = lx - w / 2 - pad
        else:
            x0 = lx
        x1 = x0 + w + 2 * pad
        y0, y1 = ly, ly + h + 2 * pad
        if box:
            self.d.rounded_rectangle([x0, y0, x1, y1], radius=8 * self.k, fill=(255, 255, 255), outline=LEAD, width=max(2, int(2 * self.k)))
        self.d.multiline_text((x0 + pad, y0 + pad - 2 * self.k), text, font=f, fill=color, spacing=4)
        return (x0, y0, x1, y1)

    def _arrow(self, tip, direction, size):
        ang = math.atan2(direction[1], direction[0])
        a1 = ang + math.radians(160); a2 = ang - math.radians(160)
        pts = [tip, (tip[0] + size * math.cos(a1), tip[1] + size * math.sin(a1)),
               (tip[0] + size * math.cos(a2), tip[1] + size * math.sin(a2))]
        self.d.polygon(pts, fill=DIM)

    def dim(self, p1, p2, text, offset=(0, 0), ext1=None, ext2=None, size=30, text_shift=(0, 0), text_align="center",
            outside=False, pixel=False):
        """Linear dimension between 3D points p1, p2 (pixels if pixel=True). offset: pixel shift of the dimension
        line from the projected points. outside=True draws the arrows outside, pointing inward."""
        a = p1 if pixel else self.P(p1); b = p2 if pixel else self.P(p2)
        A = (a[0] + offset[0], a[1] + offset[1]); B = (b[0] + offset[0], b[1] + offset[1])
        lw = max(2, int(3 * self.k))
        # extension lines (slightly past the dim line)
        for p, q in ((a, A), (b, B)):
            dx, dy = q[0] - p[0], q[1] - p[1]
            L = math.hypot(dx, dy) or 1
            q2 = (q[0] + dx / L * 10 * self.k, q[1] + dy / L * 10 * self.k)
            self.d.line([p, q2], fill=DIM, width=max(1, int(2 * self.k)))
        self.d.line([A, B], fill=DIM, width=lw)
        L = math.hypot(B[0] - A[0], B[1] - A[1]) or 1
        u = ((B[0] - A[0]) / L, (B[1] - A[1]) / L)
        asz = 22 * self.k
        if outside:
            e = 2.2 * asz
            A2 = (A[0] - u[0] * e, A[1] - u[1] * e); B2 = (B[0] + u[0] * e, B[1] + u[1] * e)
            self.d.line([A2, B2], fill=DIM, width=lw)
            self._arrow(A, u, asz)
            self._arrow(B, (-u[0], -u[1]), asz)
        else:
            self._arrow(A, (-u[0], -u[1]), asz)
            self._arrow(B, u, asz)
        mx, my = (A[0] + B[0]) / 2 + text_shift[0], (A[1] + B[1]) / 2 + text_shift[1]
        self.label((mx, my), text, size=size, align=text_align, color=DIM)

    def title(self, text, sub=None, size=48):
        f = font(int(size * self.k), True)
        self.d.text((40 * self.k, 28 * self.k), text, font=f, fill=INK)
        if sub:
            fs = font(int(size * 0.55 * self.k))
            b = self.d.textbbox((0, 0), text, font=f)
            self.d.text((40 * self.k, 28 * self.k + (b[3] - b[1]) + 22 * self.k), sub, font=fs, fill=(80, 86, 96))

    def footer(self, text, size=24):
        f = font(int(size * self.k))
        b = self.d.textbbox((0, 0), text, font=f)
        self.d.text((40 * self.k, self.H - (b[3] - b[1]) - 36 * self.k), text, font=f, fill=(90, 96, 106))

    def save(self, path):
        self.im.save(path)
