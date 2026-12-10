"""Figures for the glove-vs-rig study."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"R_rig": "#2e7d32", "G1_target": "#1565c0", "G0_naive": "#c62828"}
SHORT = {"R_rig": "Rig (final design)", "G1_target": "Glove, force-target", "G0_naive": "Glove, naive peak force"}


def _bars(ax, names, vals, cols, fmt, err=None, xtext=None):
    y = np.arange(len(names))
    ax.barh(y, vals, color=cols, xerr=err, ecolor="#444", capsize=3)
    xt = np.asarray(vals if xtext is None else xtext)
    for yi, v, x in zip(y, vals, xt):
        ax.text(x, yi, " " + fmt.format(v), va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.3)


def make_plots(df, lev, sens, out):
    # 1 headline ---------------------------------------------------------------------------------------
    d = df[df.config.isin(COL)].set_index("config").loc[["R_rig", "G1_target", "G0_naive"]].reset_index()
    names = [SHORT[c] for c in d.config]
    cols = [COL[c] for c in d.config]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    lo = (d.acc - d.acc_lo).values; hi = (d.acc_hi - d.acc).values
    _bars(axs[0], names, d.acc, cols, "{:.0%}", err=np.vstack([lo, hi]), xtext=d.acc_hi.values)
    axs[0].set_title("3-class accuracy (fresh / 1-day / 2-day), 95 % CI", fontsize=10); axs[0].set_xlim(0, 1.1)
    _bars(axs[1], names, d.retest_cv, cols, "{:.1%}")
    axs[1].set_title("test-retest CV of the firmness reading", fontsize=10)
    _bars(axs[2], names, d.false_pf, cols, "{:.1%}")
    axs[2].set_title("wrong pass/fail", fontsize=10)
    _bars(axs[3], names, d.firm_rmse_log, cols, "{:.2f}")
    axs[3].set_title("firmness error (RMS of ln est / true)", fontsize=10)
    fig.suptitle("Glove vs rig: seeded Monte-Carlo SIMULATION (not hardware), 6 simulated wearers, 3 squeezes per sample",
                 weight="bold", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "headline_glove_vs_rig.png", dpi=110); plt.close(fig)

    # 2 levers ------------------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.5), sharey=True)
    rig = df[df.config == "R_rig"].iloc[0]
    nm = [textwrap.fill(f"{r.config.split('_')[0]}  {r.label}", 52) for r in lev.itertuples()]
    cc = ["#1565c0" if "gap" not in c.lower() else "#6a1b9a" for c in lev.config]
    lo = (lev.acc - lev.acc_lo).values; hi = (lev.acc_hi - lev.acc).values
    _bars(axs[0], nm, lev.acc, cc, "{:.0%}", err=np.vstack([lo, hi]), xtext=lev.acc_hi.values)
    axs[0].axvline(rig.acc, color="#2e7d32", ls="--"); axs[0].set_xlim(0, 1.1)
    axs[0].set_title("accuracy (green dashed = rig)", fontsize=10)
    _bars(axs[1], nm, lev.retest_cv, cc, "{:.1%}")
    axs[1].axvline(rig.retest_cv, color="#2e7d32", ls="--"); axs[1].set_title("test-retest CV", fontsize=10)
    _bars(axs[2], nm, lev.false_pf, cc, "{:.1%}")
    axs[2].axvline(rig.false_pf, color="#2e7d32", ls="--"); axs[2].set_title("wrong pass/fail", fontsize=10)
    fig.suptitle("What would make the glove better (force-target glove; purple = needs extra hardware)", weight="bold")
    fig.tight_layout(); fig.savefig(out / "glove_levers.png", dpi=110); plt.close(fig)

    # 3 sensitivity -------------------------------------------------------------------------------------
    if sens is not None and len(sens):
        fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
        for ax, which, title in [(axs[0], "target", "force-target glove"), (axs[1], "naive", "naive glove")]:
            s = sens[sens.which == which]
            base = float(s[s.param == "BASE"].acc.iloc[0])
            keys = [k for k in s.param.unique() if k != "BASE"]
            lo = np.array([float(s[(s.param == k) & (s.mult == .5)].acc.iloc[0]) - base for k in keys])
            hi = np.array([float(s[(s.param == k) & (s.mult == 1.5)].acc.iloc[0]) - base for k in keys])
            order = np.argsort(-np.maximum(abs(lo), abs(hi)))
            y = np.arange(len(keys))
            ax.barh(y, lo[order] * 100, color="#90caf9", label="x0.5 (n_squeeze 1)")
            ax.barh(y, hi[order] * 100, color="#ef9a9a", label="x1.5 (n_squeeze 5)")
            ax.set_yticks(y); ax.set_yticklabels([keys[i] for i in order], fontsize=9); ax.invert_yaxis()
            ax.axvline(0, color="k", lw=.8); ax.grid(axis="x", alpha=.3)
            ax.set_title(f"{title}: accuracy change vs base ({base:.0%}), points", fontsize=10)
            ax.legend(fontsize=8)
        fig.suptitle("Sensitivity: each uncertain parameter x0.5 / x1.5 (60 loaves per age; run-to-run noise is about +-4 points)", weight="bold")
        fig.tight_layout(); fig.savefig(out / "glove_sensitivity.png", dpi=110); plt.close(fig)

    # 4 behaviour ---------------------------------------------------------------------------------------
    z = np.load(out / "diag.npz", allow_pickle=True)
    names_f = list(z["names"]); age = z["age"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    bins = np.array([0.5, 1.0, 1.6, 2.5, 3.5, 5.0])
    for key, vkey, lab, c in [("est1", "v", "force-target glove", "#1565c0"), ("est0", "v0", "naive glove", "#c62828")]:
        est, v = z[key], z[vkey]
        err = np.abs(np.log(est) - np.log(z["f25"])[:, None])
        mids, med = [], []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (v >= a) & (v < b)
            if m.sum() > 10:
                mids.append(np.sqrt(a * b)); med.append(np.median(err[m]))
        axs[0].plot(mids, np.array(med) * 100, "o-", color=c, label=lab)
    axs[0].set_xscale("log"); axs[0].set_xlabel("squeeze speed (mm/s, mean of the squeezes)")
    axs[0].set_ylabel("median firmness error (%)"); axs[0].grid(alpha=.3); axs[0].legend()
    axs[0].set_title("Does the wearer's speed matter?", fontsize=10)
    for ax, nm, lab in [(axs[1], "glove_relax_ratio", "force left after the 2 s hold / peak"),
                        (axs[2], "glove_t_rise_s", "ln(time to reach 1 N, s)")]:
        c = names_f.index(nm)
        data = [z["X1"][age == a, c] for a in range(3)]
        bp = ax.boxplot([x[np.isfinite(x)] for x in data], patch_artist=True)
        ax.set_xticklabels(["fresh", "1-day", "2-day"])
        for p, col in zip(bp["boxes"], ["#a5d6a7", "#fff59d", "#ef9a9a"]):
            p.set_facecolor(col)
        ax.set_title(lab, fontsize=10); ax.grid(axis="y", alpha=.3)
    fig.suptitle("Glove behaviour (6 simulated wearers). Overlap between the boxes is why the glove cannot match the rig",
                 weight="bold", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "glove_behaviour.png", dpi=110); plt.close(fig)


if __name__ == "__main__":  # re-draw from results/*.csv without re-running the simulation
    from pathlib import Path

    import pandas as pd
    out = Path(__file__).resolve().parent / "results"
    sp = out / "sensitivity.csv"
    make_plots(pd.read_csv(out / "results.csv"), pd.read_csv(out / "levers.csv"),
               pd.read_csv(sp) if sp.exists() else None, out)
