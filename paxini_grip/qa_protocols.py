"""Bread/dough tests expressed as rig commands (firmness, TPA, stickiness, grip, …).

Depths are measured from the probe's start position, which ``Session.prepare``
puts ``pre_travel`` mm above the detected surface. See docs/test_protocols.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from .config import (FIRMNESS_STRAIN, RELAX_HOLD_S, TEST_SPEED_MM_S, TPA_PAUSE_S, TPA_STRAIN)


@dataclass(frozen=True)
class Protocol:
    name: str
    title: str
    description: str
    build: Callable[[float, float], str]  # (thickness_mm, pre_travel_mm) -> rig command


PROTOCOLS: Dict[str, Protocol] = {
    "firmness": Protocol(
        "firmness", "Firmness (AACC 74-09 style)",
        "Single compression at 1.7 mm/s; firmness = force at 25 % strain.",
        lambda h, pre: f"PRESS {pre + FIRMNESS_STRAIN * h + 0.5:.3f} {TEST_SPEED_MM_S} 0"),
    "aacc": Protocol(
        "aacc", "Firmness, final design (AACC 25 % of measured thickness)",
        "Touch-off, park 2 mm above, AACC preset at 1.7 mm/s; F at 25 % of the measured slice thickness from the "
        "fitted surface. Needs `calibrate-platform` once (else uses the nominal thickness).",
        lambda h, pre: f"AACC {FIRMNESS_STRAIN * h:.3f} {pre:.3f}"),
    "tpa": Protocol(
        "tpa", "Texture Profile Analysis (double press)",
        "Two 40 % compressions with a 5 s pause: hardness, springiness, cohesiveness, chewiness, resilience.",
        lambda h, pre: f"TPA {pre + TPA_STRAIN * h:.3f} {TEST_SPEED_MM_S} {TPA_PAUSE_S}"),
    "relaxation": Protocol(
        "relaxation", "Stress relaxation",
        "Compress to 25 % and hold 10 s; % force decay and time constant.",
        lambda h, pre: f"PRESS {pre + FIRMNESS_STRAIN * h + 0.5:.3f} {TEST_SPEED_MM_S} {RELAX_HOLD_S}"),
    "uniformity": Protocol(
        "uniformity", "Crumb uniformity (3 spots + taxel map)",
        "Compress to 25 %, hold 1 s; spread of force across the 3 fingertips and across each taxel map.",
        lambda h, pre: f"PRESS {pre + FIRMNESS_STRAIN * h + 0.5:.3f} {TEST_SPEED_MM_S} 1"),
    "grip": Protocol(
        "grip", "3-fingertip grip / squeeze",
        "Same 25 % press as uniformity, scored as soft-gripper handling: mean pressure P=F/A, "
        "sensor CV, peak shear. Use food-safe caps. Pass/fail uses grip thresholds.",
        lambda h, pre: f"PRESS {pre + FIRMNESS_STRAIN * h + 0.5:.3f} {TEST_SPEED_MM_S} 1"),
    "stickiness": Protocol(
        "stickiness", "Dough stickiness (Chen-Hoseney style pull-off)",
        "Shallow press, 0.1 s hold, 4 mm retract at 0.5 mm/s; peak pull-off Fz and adhesion work. "
        "Needs tensile Fz (GEN4 resultant is signed — see docs).",
        lambda h, pre: f"STICK {pre + 2.0:.3f} 0.5 0.1"),
    "crust": Protocol(
        "crust", "Crust crispness (force-drop count)",
        "Slow 0.5 mm/s press 6 mm into the crust; count sudden force drops (fractures).",
        lambda h, pre: f"PRESS {pre + 6.0:.3f} 0.5 0"),
    "poke": Protocol(
        "poke", "Dough poke test",
        "Digital baker's poke: 10 mm at 5 mm/s, hold 2 s, slow retract; spring-back ratio -> proof state.",
        lambda h, pre: f"POKE {pre + 10.0:.3f} 5 2"),
}

PANEL = ["tpa", "relaxation"]  # standard per-sample panel used for ML features
# Demo panel that covers the write-up's three QA pillars + pass/fail:
QA_PANEL = ["firmness", "stickiness", "grip"]
# Final design panel (docs/final_design.md): AACC firmness on two spots + springback from the same press
FINAL_PANEL = ["aacc", "aacc"]
