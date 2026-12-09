"""Regenerate the six-tip + vision design figures into hardware/img/ (and an optional mirror dir).

    python scripts/make_design_figures.py [--mirror /workspace/paxini-design]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "hardware" / "img"
C = dict(al="#90a4ae", dark="#37474f", head="#1b5e20", tip="#212121", board="#b0bec5", bread="#ffe0b2",
         plat="#fff3e0", cam="#6a1b9a", grip="#00838f", probe="#c62828", elec="#1565c0", ring="#fdd835")


def box(ax, x, y, w, h, fc, ec="k", text="", tc="k", fs=8, lw=1.2, r=0.02, ls="-", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight)


def arrow(ax, p, q, c="k", lw=1.3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=c, lw=lw, ls=ls))


def note(ax, xy, txt, xyt, c="k", fs=7.5):
    ax.annotate(txt, xy=xy, xytext=xyt, fontsize=fs, color=c, arrowprops=dict(arrowstyle="-", color=c, lw=0.8))


# ------------------------------------------------------------------------------------
def assembly(path):
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.set_xlim(-40, 420); ax.set_ylim(-60, 400); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Paxini-Grip bread QA station: front elevation (6 tips on 3 GEN4 boards + camera)\n"
                 "≈ 300 × 220 × 370 mm  ·  Z stroke 100 mm  ·  board 1 press · board 2 gripper · board 3 handheld",
                 fontsize=11, weight="bold")
    # base + feet
    box(ax, 0, 0, 300, 8, "#9e9e9e", text="base plate 300×220×6 mm Al  +  2020 feet", fs=7.5)
    # upright
    box(ax, 10, 8, 20, 320, C["al"], r=0.5)
    ax.text(20, 335, "2020 upright\n330 mm", ha="center", fontsize=7)
    # slide module
    box(ax, 34, 140, 36, 190, "#eceff1")
    box(ax, 30, 330, 44, 40, C["dark"], text="NEMA17", tc="w", fs=8, weight="bold")
    ax.text(52, 245, "T8×8 slide\nmodule\n100 mm", ha="center", fontsize=7)
    ax.add_patch(Circle((74, 325), 4, fc="#c62828", ec="k")); note(ax, (78, 325), "home switch", (90, 352), "#c62828")
    # carriage + head (2 tips)
    box(ax, 36, 190, 32, 26, C["elec"], text="carriage", tc="w", fs=7)
    box(ax, 70, 186, 86, 30, C["head"], text="press head\n(sensor_mount.scad)", tc="w", fs=6.5)
    box(ax, 92, 216, 42, 14, C["board"], text="board 1", fs=7)
    for i, x in enumerate((98, 128)):
        box(ax, x - 8, 168, 16, 18, C["tip"], text=f"P{i}", tc="w", fs=6.5, r=0.3)
        ax.add_patch(Circle((x, 166), 7, fc="#eeeeee", ec="k", lw=0.8))
    note(ax, (128, 160), "2× GEN4 tips, 30 mm pitch\nfood-safe flat caps", (165, 150), "k")
    # platform + bread
    box(ax, 50, 8, 250, 12, C["plat"], ec="#e65100", text="removable food-safe platform · optional HX711 5 kg load cell under",
        tc="#bf360c", fs=7)
    box(ax, 72, 20, 82, 25, C["bread"], ec="#e65100", text="slice 25 mm", fs=7)
    # gripper
    box(ax, 205, 20, 74, 16, C["grip"], text="MG996R servo + jaw kit", tc="w", fs=6.5)
    for x, lab in ((214, "G0"), (264, "G1")):
        box(ax, x, 36, 8, 34, "#80cbc4", ec=C["grip"])
        box(ax, x + (8 if lab == "G0" else -10), 44, 10, 16, C["tip"], text=lab, tc="w", fs=5.5, r=0.2)
    ax.add_patch(Circle((243, 52), 15, fc=C["bread"], ec="#e65100"))
    ax.text(243, 52, "roll", ha="center", va="center", fontsize=6.5)
    box(ax, 222, 74, 42, 12, C["board"], text="board 2", fs=6.5)
    note(ax, (245, 36), "pinch gripper (board 2): squeeze test", (120, 100), C["grip"])
    # camera arm
    box(ax, 282, 8, 18, 302, C["al"], r=0.5)   # rear-right camera upright
    box(ax, 160, 300, 140, 10, C["al"], r=0.5)
    ax.text(230, 314, "2020 camera upright + arm (rear right)", ha="center", fontsize=7)
    box(ax, 175, 272, 40, 28, C["cam"], text="1080p\nUVC cam", tc="w", fs=7)
    ax.add_patch(Rectangle((165, 266), 60, 6, fc=C["ring"], ec="k"))
    ax.text(228, 284, "LED ring\nlight", fontsize=7, va="center")
    ax.add_patch(Polygon([[180, 266], [210, 266], [300, 22], [60, 22]], closed=True, fc=C["cam"], alpha=0.06, ec=C["cam"], ls="--"))
    note(ax, (195, 266), "views platform + gripper\n(head parked at home)", (215, 225), C["cam"])
    # electronics
    box(ax, 315, 120, 95, 150, "#e3f2fd", ec=C["elec"], ls="--")
    ax.text(362, 260, "electronics (rear)", ha="center", fontsize=8, color=C["elec"], weight="bold")
    for k, t in enumerate(["ESP32 + TMC2209", "servo 6 V 3 A buck", "12 V 5 A PSU", "E-stop (NC)", "7-port powered hub",
                           "→ PC: 3 boards + ESP32 + cam"]):
        ax.text(362, 240 - k * 20, t, ha="center", fontsize=7, color=C["elec"])
    # handheld inset
    box(ax, 315, -50, 100, 60, "#ffebee", ec=C["probe"], ls="--")
    ax.text(365, 2, "board 3: handheld probe", ha="center", fontsize=7.5, color=C["probe"], weight="bold")
    ax.add_patch(Polygon([[325, -20], [345, -10], [400, -10], [405, -25], [345, -32]], fc="#ef9a9a", ec=C["probe"]))
    for y in (-14, -26):
        ax.add_patch(Rectangle((320, y - 3), 6, 6, fc=C["tip"]))
    ax.text(365, -42, "2 tips · board inside · USB → laptop", ha="center", fontsize=6.5)
    # dims
    arrow(ax, (0, -15), (300, -15), "#1565c0", style="<|-|>"); ax.text(150, -26, "≈ 300 mm", ha="center", fontsize=8, color="#1565c0")
    arrow(ax, (-20, 0), (-20, 370), "#1565c0", style="<|-|>"); ax.text(-32, 185, "≈ 370 mm", rotation=90, va="center", fontsize=8, color="#1565c0")
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def exploded(path):
    fig, ax = plt.subplots(figsize=(12, 8.5)); ax.set_xlim(0, 12); ax.set_ylim(0, 8.6); ax.axis("off")
    ax.set_title("Exploded parts: what to buy / print (six-tip + vision)", fontsize=13, weight="bold")
    groups = [
        ("Z press (board 1)", C["head"], ["NEMA17 + T8 slide module 100 mm", "Press head (PETG print) ×1",
                                          "2× GEN4 tip + board 1 (Paxini)", "Food-safe flat caps ×6", "KW12 home switch"]),
        ("Gripper (board 2)", C["grip"], ["Servo parallel-jaw gripper kit", "MG996R metal-gear servo",
                                          "Gripper finger adapters (print) ×2", "2× GEN4 tip + board 2 (Paxini)", "6 V 3 A buck (servo)"]),
        ("Handheld (board 3)", C["probe"], ["Probe shell, 2 halves (print)", "2× GEN4 tip + board 3 (Paxini)",
                                            "USB-C/A cable 2 m (braided)", "M3 heat-set inserts + screws", "Carry case (optional)"]),
        ("Vision", C["cam"], ["1080p UVC USB camera (fixed focus)", "LED ring light 10–12 in, USB",
                              "Camera arm: 2020 ×250 mm + bracket", "1/4\" ball-head mount", "18% grey card + ruler (calib.)"]),
        ("Frame + electronics", C["elec"], ["2020 extrusion ~2 m + brackets", "Base plate 300×220×6 mm",
                                            "ESP32 DevKit + TMC2209 + exp. board", "12 V 5 A PSU, E-stop", "7-port powered USB hub"]),
    ]
    for k, (title, col, items) in enumerate(groups):
        x = 0.2 + (k % 3) * 3.95; y = 4.5 if k < 3 else 0.4
        box(ax, x, y, 3.7, 3.6, "#fafafa", ec=col, lw=2, r=0.08)
        ax.text(x + 1.85, y + 3.3, title, ha="center", fontsize=11, weight="bold", color=col)
        for i, it in enumerate(items):
            box(ax, x + 0.15, y + 2.55 - i * 0.6, 3.4, 0.48, "white", ec=col, text=it, fs=8, r=0.05)
    box(ax, 8.15, 0.4, 3.7, 3.6, "#fffde7", ec="#f9a825", lw=2, r=0.08)
    ax.text(10, 3.65, "Paxini-supplied", ha="center", fontsize=11, weight="bold", color="#f57f17")
    ax.text(10, 2.2, "3 × GEN4 comm boards\n6 × DP-S2015-Elite fingertips\n6 × FPC/DF53 cables\n\n"
                     "2 tips per board:\nboard 1 press · board 2 gripper\nboard 3 handheld", ha="center", va="center", fontsize=9)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def wiring(path):
    fig, ax = plt.subplots(figsize=(13, 8)); ax.set_xlim(0, 13); ax.set_ylim(0, 8); ax.axis("off")
    ax.set_title("Wiring: 3 GEN4 boards (2 tips each) + ESP32 (stepper + servo) + USB camera", fontsize=13, weight="bold")
    box(ax, 5, 6.6, 3, 1.0, "#e8f5e9", ec="#2e7d32", text="PC (host)\npaxini-grip CLI / dashboard", fs=9, tc="#1b5e20")
    box(ax, 5, 5.0, 3, 1.0, "#fce4ec", ec="#880e4f", text="7-port powered USB hub\n(own 5 V adapter)", fs=9, tc="#880e4f")
    arrow(ax, (6.5, 6.0), (6.5, 6.6), "#880e4f")
    devs = [(0.2, "Board 1 · press", "tips P0, P1\n/dev/ttyUSB1", C["head"]),
            (2.8, "Board 2 · gripper", "tips G0, G1\n/dev/ttyUSB2", C["grip"]),
            (8.0, "ESP32 DevKit", "USB 115200\n/dev/ttyUSB0", C["elec"]),
            (10.6, "USB camera", "UVC 1080p\nindex 0", C["cam"])]
    for x, t, s, col in devs:
        box(ax, x, 3.2, 2.3, 1.2, "white", ec=col, lw=2, text=f"{t}\n{s}", fs=8.5, tc=col)
        arrow(ax, (x + 1.15, 4.4), (5 + (x / 13) * 3, 5.0), col)
    for x, labs in ((0.2, ("P0", "P1")), (2.8, ("G0", "G1"))):
        for k, l in enumerate(labs):
            box(ax, x + 0.15 + k * 1.1, 1.9, 0.9, 0.7, C["tip"], text=l, tc="w", fs=8)
            ax.plot([x + 0.6 + k * 1.1, x + 0.6 + k * 1.1], [2.6, 3.2], color="orange", lw=2)
    ax.text(2.6, 1.6, "DF53/FPC 130 mm, 2 per board", ha="center", fontsize=8)
    box(ax, 5.2, 1.8, 2.6, 1.1, "#ffebee", ec=C["probe"], lw=2, text="Board 3 · handheld\ntips H0, H1 → laptop USB\n(or spare on hub)",
        fs=8, tc=C["probe"])
    arrow(ax, (6.5, 2.9), (6.5, 5.0), C["probe"], ls="--")
    # ESP32 side
    box(ax, 8.0, 1.6, 2.3, 1.2, "#fff3e0", ec="#e65100", text="TMC2209 → NEMA17\nGPIO25/26/27\nVM 12 V via E-stop", fs=7.5, tc="#e65100")
    box(ax, 10.6, 1.6, 2.3, 1.2, "#e0f7fa", ec=C["grip"], text="MG996R servo\nsignal GPIO13\n6 V buck from 12 V", fs=7.5, tc=C["grip"])
    arrow(ax, (9.15, 3.2), (9.15, 2.8), "#e65100"); arrow(ax, (9.9, 3.2), (11.2, 2.8), C["grip"])
    box(ax, 8.0, 0.25, 4.9, 1.0, "#f5f5f5", ec="k", text="12 V 5 A PSU → E-stop NC → TMC2209 VM + 6 V/3 A buck (servo)\n"
        "GPIO32 home switch · GPIO33 E-stop sense · common GND rig side", fs=7.5)
    box(ax, 10.6, 4.7, 2.3, 0.7, "#fffde7", ec="#f9a825", text="LED ring light: USB 5 V\n(hub or own adapter)", fs=7.5)
    ax.text(3.3, 0.4, "Paxini boards are USB-powered: never feed 12 V into them.\nE-stop cuts motor + servo power and opens the jaws.",
            ha="center", fontsize=8.5, color="#b71c1c")
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def test_modes(path):
    import numpy as np
    from paxini_grip.bread_model import SampleSpec
    from paxini_grip.gripper import MockGripper
    from paxini_grip.handheld import mock_hand_press
    from paxini_grip.logging_io import SampleMeta
    from paxini_grip.session import Session
    from paxini_grip.vision import MockCamera

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("Functional tests (mock data): board 1 press · board 2 gripper · board 3 handheld · camera",
                 fontsize=13, weight="bold")
    s = Session.mock(SampleSpec(seed=3), save=False)
    m = SampleMeta(sample_id="fig")
    r = s.run_test("firmness", m)
    ax = axs[0, 0]
    for i in range(2):
        ax.plot(r.df["pos_mm"], r.df[f"s{i}_fz"], label=f"tip P{i}")
    ax.axvline(r.df["pos_mm"].iloc[0] + 2 + 6.25, color="r", ls="--", lw=1)
    ax.set_title(f"Firmness (AACC 25 % = 6.25 mm): F25 {r.features['firm_f25']:.2f} N"); ax.set_xlabel("pos mm"); ax.legend()
    r = s.run_test("tpa", m)
    ax = axs[0, 1]; ax.plot(r.df["t_s"], r.df["fz_mean"], color="k")
    ax.set_title(f"TPA double press: springiness {r.features['tpa_springiness']:.2f}"); ax.set_xlabel("t s")
    ax = axs[0, 2]
    t = np.linspace(0, 10, 800); x = np.clip((t - 3.4) / 0.6, 0, None)
    f = np.where(t < 3, 0.6 * t / 3, np.where(t < 3.2, 0.6, np.where(t < 3.4, 0.6 * (3.4 - t) / 0.2, -0.5 * x * np.exp(1 - x))))
    ax.plot(t, f, color="#6d4c41"); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Stickiness pull-off (illustrative; negative = tension)"); ax.set_xlabel("t s")
    ax = axs[1, 0]
    for age, c in ((3, "tab:green"), (80, "tab:red")):
        d = MockGripper(SampleSpec(age_h=age, seed=1)).squeeze()
        ax.plot(d["pos_mm"], d["fz_mean"], color=c, label=f"{age} h old")
    ax.axhline(3.0, color="gray", ls=":", lw=1); ax.text(1, 3.1, "GHOLD at force limit", fontsize=8)
    ax.set_title("Squeeze (gripper, board 2): stiffness N/mm"); ax.set_xlabel("jaw closure mm"); ax.legend()
    ax = axs[1, 1]
    d = mock_hand_press(SampleSpec(seed=4))
    ax.plot(d["t_s"], d["s0_fz"], label="H0"); ax.plot(d["t_s"], d["s1_fz"], label="H1")
    ax.set_title("Handheld probe (board 3): peak, tilt, rise time"); ax.set_xlabel("t s"); ax.legend()
    ax = axs[1, 2]
    fr = MockCamera(SampleSpec(seed=5, uniformity=0.6)).grab()
    ax.imshow(np.hstack([fr.top[:, 80:560], fr.slice[:, 80:560]])[:, :, ::-1]); ax.axis("off")
    ax.set_title("Camera: crust colour + size (left), crumb cells (right)")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def scad_views(path):
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    parts = [("sensor_mount.scad", "press head (2 tips + board 1)", "0,10,15,55,0,25,220", []),
             ("gripper_finger.scad", "gripper finger (×2)", "0,10,25,60,0,40,170", []),
             ("handheld_probe.scad", "handheld probe (board 3)", "0,40,0,55,0,30,330", ["-D", "half=0"])]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (f, title, cam, extra) in zip(axs, parts):
        out = tmp / (f + ".png")
        subprocess.run(["openscad", *extra, f"--camera={cam}", "--imgsize=700,560", "--colorscheme=Tomorrow",
                        "-o", str(out), str(ROOT / "hardware" / f)], check=True, capture_output=True)
        ax.imshow(plt.imread(out)); ax.axis("off"); ax.set_title(title, fontsize=11)
    fig.suptitle("3D-printed parts (OpenSCAD, parametric: measure the tips first)", fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mirror"); a = ap.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)
    jobs = {"assembly_overview.png": assembly, "exploded_parts.png": exploded, "wiring_six_tip.png": wiring,
            "test_modes.png": test_modes, "printed_parts_views.png": scad_views}
    for name, fn in jobs.items():
        fn(IMG / name); print("wrote", IMG / name)
    shutil.copy(IMG / "wiring_six_tip.png", IMG / "wiring_gen4.png")  # old name kept, now shows the six-tip wiring
    if a.mirror:
        for name in list(jobs) + ["wiring_gen4.png"]:
            shutil.copy(IMG / name, Path(a.mirror) / name)


if __name__ == "__main__":
    main()
