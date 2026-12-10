"""Glove demo: three loaves (fresh / day-old / stale), three squeezes each, beep + verdict.

    python scripts/glove_demo.py                     # mock, no hardware; also writes docs/img/glove_demo.png
    python scripts/glove_demo.py --live --port ...   # real board 2 on the glove (terminal bell on the beep)

Mock mode trains the classifier on simulated squeezes by random wearers, then judges loaves it has not seen,
squeezed by a wearer with a different speed each time. Replace the mock model with one trained on real glove
data as soon as there is any (see docs/glove_design.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paxini_grip.bread_model import SampleSpec
from paxini_grip.gen import set_generation
from paxini_grip.glove import (GloveClassifier, GloveConfig, MockHand, analyze_squeeze, average_features,
                               capture_squeeze, glove_verdict, mock_glove_dataset, mock_squeeze, quality_flags)
from paxini_grip.taxels import taxel_xy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="real board instead of the mock hand")
    ap.add_argument("--port", default=None, help="serial port of board 2 (live)")
    ap.add_argument("--model", default=None, help="GloveClassifier .joblib; default: train a mock one")
    ap.add_argument("--squeezes", type=int, default=3)
    ap.add_argument("--target", type=float, default=1.0)
    ap.add_argument("--png", default="docs/img/glove_demo.png", help="mock mode: where to save the force traces")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args(argv)

    set_generation(4)
    cfg = GloveConfig(target_n=a.target)
    xy = taxel_xy()
    if a.model:
        clf = GloveClassifier.load(a.model)
    else:
        print("training a mock-only classifier ...")
        df = mock_glove_dataset(40, seed=0, cfg=cfg, squeezes=3)
        clf = GloveClassifier().fit(df, df["label"])
    reader = None
    if a.live:
        from paxini_grip.sensor import open_sensor_reader
        reader = open_sensor_reader(a.port, n_sensors=2)
    rng = np.random.default_rng(a.seed)
    traces = {}
    try:
        for name, age in (("fresh", 3.0), ("day-old", 32.0), ("stale", 80.0)):
            print(f"\n== {name} loaf ==")
            good = []
            tries = 0
            while len(good) < a.squeezes and tries < a.squeezes + 3:
                tries += 1
                if reader is None:
                    hand = MockHand(speed_mm_s=float(np.exp(rng.normal(np.log(2.2), 0.3))),
                                    react_s=float(rng.uniform(0.15, 0.4)))
                    b = mock_squeeze(SampleSpec(age_h=age, seed=int(rng.integers(1 << 30))), hand, cfg)
                    print(f"  squeeze {tries}: closing at {hand.speed_mm_s:.1f} mm/s ... BEEP ... hold ... release")
                else:
                    input(f"  squeeze {tries}: press Enter, then pinch slowly until the beep ")
                    b = capture_squeeze(reader, cfg, on_event=lambda ev, t: print("\a", ev) if ev in ("beep", "release") else None)
                f = analyze_squeeze(b.t, b.fz, b.taxels_fz, xy, cfg)
                flags = quality_flags(f, cfg)
                traces.setdefault(name, []).append((b.t, b.fz.mean(axis=1)))
                if flags:
                    print("   redo:", "; ".join(flags))
                else:
                    good.append(f)
            v = glove_verdict(average_features(good), clf, cfg) if good else {"status": "retry", "reasons": ["no usable squeeze"], "proba": {}}
            print(f"  VERDICT: {v['status'].upper()}  {'; '.join(v['reasons'])}")
    finally:
        if reader:
            reader.close()
    if reader is None and a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for (name, tr), col in zip(traces.items(), ("tab:green", "tab:orange", "tab:red")):
            for k, (t, f) in enumerate(tr):
                ax.plot(t, f, color=col, alpha=.8, label=name if k == 0 else None)
        ax.axhline(cfg.target_n, ls="--", color="k", lw=.8)
        ax.text(0.2, cfg.target_n + 0.03, "beep at target", fontsize=8)
        ax.set(xlabel="time (s)", ylabel="mean tip force (N)", title="Glove squeezes (mock hand): beep at 1 N, 2 s hold, release")
        ax.legend()
        fig.tight_layout()
        Path(a.png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.png, dpi=110)
        print("saved", a.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
