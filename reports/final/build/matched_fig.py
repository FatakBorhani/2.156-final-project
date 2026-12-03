"""Report figure for Test 23: best distance to feasible against high-fidelity runs, ML vs. no ML."""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/leifakerley/Documents/Repo/2.156-final-project/"
sys.path[:0] = [R + "scripts/feasibility_tests", R + "scripts"]
import matched_test as mt  # noqa: E402

OUT = R + "reports/final/figures/"
ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
colors = {"plain": "#d95926", "ml": "#2a78d6"}
labels = {"plain": "no ML", "ml": "cVAE starts"}
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": muted, "xtick.color": muted,
                     "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": ink})

fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=True)
for ax, ar in zip(axs, mt.TARGETS):
    reached = {}
    for arm in ("plain", "ml"):
        reached[arm] = 0
        for j, s in enumerate(mt.SEEDS):
            t = mt.trace(arm, ar, s, False)
            g = np.clip(t["best_gap"], 1e-3, None)
            ax.step(np.arange(1, len(g) + 1), g, where="post", color=colors[arm], lw=1.3,
                    label=labels[arm] if j == 0 else None)
            if t["reached"]:
                reached[arm] += 1
                k = t["hi_runs_to_feasible"]
                ax.plot(k, g[k - 1], "o", color=colors[arm], ms=4)
    ax.axhline(0.01, color=ink, ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 0.25)
    ax.set_xlim(0, 62)
    ax.set_title(f"A ≤ {ar:g}: {reached['ml']}/3 vs. {reached['plain']}/3", fontsize=8, color=ink)
    ax.set_xlabel("high-fidelity runs")
    ax.grid(color=grid, lw=0.5)
    ax.set_axisbelow(True)
axs[0].set_ylabel("best distance to feasible")
axs[0].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(w_pad=0.6)
fig.savefig(OUT + "matched.png", dpi=300)
