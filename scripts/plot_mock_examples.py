"""Render docs/img/mock_curves.png: TPA curves and taxel maps for fresh / day-old / stale (mock)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paxini_grip.bread_model import SampleSpec
from paxini_grip.session import Session, meta_from_spec
from paxini_grip.sync import taxel_matrix
from paxini_grip.taxels import taxel_xy

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
xy = taxel_xy()
for age, label, col in ((3, "fresh (3 h)", "tab:green"), (32, "day-old (32 h)", "tab:orange"), (80, "stale (80 h)", "tab:red")):
    spec = SampleSpec(age_h=age, seed=4)
    r = Session.mock(spec, save=False).run_test("tpa", meta_from_spec(spec))
    df = r.df
    c = df["fz_sum"].to_numpy() >= 0.1
    x0 = df["pos_mm"].to_numpy()[np.argmax(c)]
    axes[0].plot(df["pos_mm"] - x0, df["fz_mean"], color=col, label=label)
    axes[1].plot(df["t_s"], df["fz_mean"], color=col, label=label)
    if age == 80:
        k = int(df["fz_mean"].to_numpy().argmax())
        m = np.nanmean(taxel_matrix(df.iloc[k - 5:k + 5], 1), axis=0)
        sc = axes[2].scatter(xy[:, 0], xy[:, 1], c=m, s=260, marker="h", cmap="inferno", edgecolors="0.6")
        fig.colorbar(sc, ax=axes[2], label="taxel Fz (N)")
axes[0].set(xlabel="depth from contact (mm)", ylabel="mean Fz per fingertip (N)", title="TPA force vs depth (mock)")
axes[1].set(xlabel="time (s)", ylabel="mean Fz (N)", title="TPA double press over time (mock)")
axes[2].set(title="52-taxel map at peak, centre fingertip (stale, mock)", aspect="equal", xticks=[], yticks=[])
for a in axes[:2]:
    a.grid(alpha=0.3); a.legend()
fig.tight_layout()
fig.savefig("docs/img/mock_curves.png", dpi=110)
print("wrote docs/img/mock_curves.png")
