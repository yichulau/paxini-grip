"""Figures for the design-comparison study."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHORT = {
    "C0_claude": "Claude baseline", "C1_guide": "+ slicing guide", "C2_rigid": "+ rigid mount",
    "C3_6p25": "+ 6.25 mm poke", "C4_2press": "+ 2 presses", "C5_1tip": "1 tip only",
    "C6_interp": "+ F@5mm via time", "B0_esp32_same": "ESP32, else same", "B1_touchoff": "ESP32 + touch-off 6.25",
    "B2_strain": "ESP32 + strain 25 %", "F1_final_1press": "Final, 1 press", "F_final": "FINAL",
    "F2_final_vhb": "Final, VHB", "F3_final_hand": "Final, hand-cut", "F4_final_thr": "Final, thr contact",
    "F5_final_6p25": "Final, fixed 6.25", "A_best": "ZK-SMC02 best-practice",
}


def make_plots(df, sens, raw, out):
    names = [SHORT.get(c, c) for c in df["config"]]
    col = ["#c62828" if c.startswith("C0") else "#2e7d32" if c == "F_final" else
           "#f9a825" if c == "A_best" else "#90a4ae" for c in df["config"]]
    # 1 headline
    fig, axs = plt.subplots(1, 4, figsize=(18, 6.5), sharey=True)
    y = np.arange(len(df))
    for ax, key, title, fmt in [(axs[0], "acc", "3-class accuracy (fresh/1d/2d), CV", "{:.0%}"),
                                (axs[1], "retest_cv", "test-retest CV of firmness", "{:.1%}"),
                                (axs[2], "d_fresh_1d", "Cohen's d fresh vs 1-day (log F)", "{:.2f}"),
                                (axs[3], "sb_sd", "springback error SD vs truth (bias removed)", "{:.3f}")]:
        ax.barh(y, df[key], color=col)
        for yi, v in zip(y, df[key]):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(axis="x", alpha=.3)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=9); axs[0].invert_yaxis()
    fig.suptitle("Design comparison: seeded Monte-Carlo SIMULATION (not hardware). Red = Claude, green = final, "
                 "yellow = cheapest ZK-SMC02 best-practice", fontsize=11, weight="bold")
    fig.tight_layout(); fig.savefig(out / "headline_metrics.png", dpi=110); plt.close(fig)

    # 2 distributions Claude vs final
    from simulate import loaf_table, configs
    cmap = {c.name: c for c in configs()}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, cname in zip(axs, ("C0_claude", "A_best", "F_final")):
        res, W = raw[cname]
        firm, _, _ = loaf_table(cmap[cname], res, W)
        for a, c, lab in zip((0, 1, 2), ("tab:green", "tab:orange", "tab:red"), ("fresh", "1-day", "2-day")):
            v = firm[W["age"] == a, 0]
            ax.hist(v[np.isfinite(v)], bins=25, alpha=.55, color=c, label=lab)
        ax.set_title(SHORT[cname]); ax.set_xlabel("measured firmness per tip (N)"); ax.legend()
    fig.suptitle("Firmness distributions by age (simulation)", weight="bold")
    fig.tight_layout(); fig.savefig(out / "firmness_distributions.png", dpi=110); plt.close(fig)

    # 3 one-factor deltas vs Claude
    base = df.set_index("config").loc["C0_claude"]
    ofat = ["C1_guide", "C2_rigid", "C3_6p25", "C4_2press", "C5_1tip", "C6_interp", "B0_esp32_same", "B1_touchoff",
            "B2_strain"]
    d = df.set_index("config").loc[ofat]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    yy = np.arange(len(ofat))
    for ax, key, title, sign in [(axs[0], "acc", "Δ accuracy (pp)", 100), (axs[1], "retest_cv", "Δ test-retest CV (pp, lower better)", 100),
                                 (axs[2], "sb_sd", "Δ springback error SD (lower better)", 1)]:
        dv = (d[key] - base[key]) * sign
        ax.barh(yy, dv, color=["#2e7d32" if (v > 0) == (key == "acc") else "#c62828" for v in dv])
        for yi, v in zip(yy, dv):
            ax.text(v, yi, f" {v:+.2f}", va="center", fontsize=8)
        ax.axvline(0, color="k", lw=.8); ax.set_title(title, fontsize=10); ax.grid(axis="x", alpha=.3)
    axs[0].set_yticks(yy); axs[0].set_yticklabels([SHORT[c] for c in ofat]); axs[0].invert_yaxis()
    fig.suptitle("One factor at a time, starting from Claude's rig (simulation)", weight="bold")
    fig.tight_layout(); fig.savefig(out / "ofat_deltas.png", dpi=110); plt.close(fig)

    # 4 sensitivity
    if sens is not None and len(sens):
        piv = sens.pivot_table(index=["param", "mult"], columns="config", values="acc")
        fig, ax = plt.subplots(figsize=(11, 7))
        labels = [f"{p} ×{m}" for p, m in piv.index]
        yy = np.arange(len(piv))
        for cname, c in (("C0_claude", "#c62828"), ("A_best", "#f9a825"), ("F_final", "#2e7d32")):
            ax.plot(piv[cname], yy, "o", color=c, label=SHORT[cname])
        ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
        ax.set_xlabel("3-class accuracy"); ax.grid(alpha=.3); ax.legend()
        ax.set_title("Sensitivity: each uncertain parameter ×0.5 / ×1.5 (simulation)", weight="bold")
        fig.tight_layout(); fig.savefig(out / "sensitivity.png", dpi=110); plt.close(fig)
