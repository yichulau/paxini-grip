"""Vision + touch fusion: one verdict per sample and a "vision vs touch" table.

Each row of the comparison pairs a camera measurement with the tactile
measurement that answers the same baker question, so judges can see where the
two agree and where touch adds information the camera cannot (firmness,
stickiness, springiness).
"""
from __future__ import annotations

from typing import Dict, List

from .features import pass_fail
from .vision import vision_pass_fail

# (question, vision metric, touch metric, note)
VISION_VS_TOUCH = [
    ("Crumb evenness", "vis_cell_area_cv", "unif_sensor_cv", "camera: cell-size spread · touch: force spread across tips"),
    ("Crumb openness", "vis_porosity", "firm_f25", "open crumb is usually softer (lower F25)"),
    ("Bake / doneness", "vis_browning_index", "tpa_springiness", "colour vs elastic recovery"),
    ("Size / shape", "vis_aspect", "squeeze_deform_mm", "outline vs how far the jaws travel"),
    ("Staling", "vis_L", "firm_f25", "camera barely sees staling; touch does"),
    ("Stickiness", None, "stick_peak_pull_n", "touch only"),
]

TOUCH_TESTS = ("firmness", "stickiness", "grip", "squeeze", "poke", "probe")


def vision_vs_touch(vis: Dict[str, float], touch: Dict[str, float]) -> List[Dict[str, object]]:
    rows = []
    for q, vk, tk, note in VISION_VS_TOUCH:
        rows.append({"question": q, "vision_metric": vk or "—",
                     "vision": None if vk is None else vis.get(vk),
                     "touch_metric": tk, "touch": touch.get(tk), "note": note})
    return rows


def fused_verdict(touch: Dict[str, float], vis: Dict[str, float], tests_run=None) -> Dict[str, object]:
    """Overall pass only if every touch test that ran and every vision band passes."""
    checks: Dict[str, Dict[str, object]] = {}
    for t in tests_run or TOUCH_TESTS:
        pf = pass_fail(t, touch)
        if pf["status"] != "n/a" and pf.get("value") is not None and not (
                pf["reason"].endswith("missing") and tests_run is None):
            checks[f"touch:{t}"] = pf
    for k, pf in vision_pass_fail(vis).items():
        checks[f"vision:{k}"] = pf
    fails = [k for k, v in checks.items() if v["status"] != "pass"]
    return {"status": "pass" if checks and not fails else "fail", "fails": fails, "checks": checks,
            "touch_ok": all(v["status"] == "pass" for k, v in checks.items() if k.startswith("touch:")),
            "vision_ok": all(v["status"] == "pass" for k, v in checks.items() if k.startswith("vision:"))}
