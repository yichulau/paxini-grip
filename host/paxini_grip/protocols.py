"""The six bread/dough tests, expressed as rig commands.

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
        "Compress to 25 %, hold 1 s; spread of force across the 3 fingertips and across each 52-taxel map.",
        lambda h, pre: f"PRESS {pre + FIRMNESS_STRAIN * h + 0.5:.3f} {TEST_SPEED_MM_S} 1"),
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
