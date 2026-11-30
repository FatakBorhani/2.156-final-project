"""Both tracks on one trade-off plot, for the poster's "Against the leaderboard" block.

Layers, back to front: the full public leaderboard front (all resolutions, 3-5 field periods),
the public 3-field-period 4x4 front, the area Track B's new designs add to it (shaded), Track A's
front, and Proxima's ALM-NGOpt entry. Colors follow the poster draft (Track A blue, Track B purple,
Proxima orange). Drawn at its print size (11 x 6.4 in) with poster-sized text.

    python scripts/poster/fig_hv_combined.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import LGB, OUT, REF_A, REF_L, evaluate, save

A_BLUE, A_FILL = "#2f6db5", "#9dbfe8"
B_PURPLE = "#6b4fd3"
PROXIMA = "#e2622a"
PUB_FILL, PUB_LINE = "#d4d4d4", "#9a9a9a"
FULL_FILL, FULL_LINE = "#f1f1f1", "#5f5f5f"
INK = "#1a1a1a"

N = json.loads((OUT / "numbers.json").read_text())


def steps(front, a_max=REF_A):
    p = np.array(front, float)
    xs = np.r_[p[:, 0], a_max]
    ys = np.r_[np.maximum.accumulate(p[:, 1]), np.maximum.accumulate(p[:, 1])[-1]]
    return xs, ys


def main() -> None:
    full = N["context"]["full_public_front"]
    pub, allf = N["public_nfp3_4x4"]["front"], N["track_b"]["front_with_ours"]
    ta, base = N["track_a"], N["paper_baseline"]
    tb = N["track_b"]["d_all_0.003"]

    plt.rcParams.update({"font.size": 17, "axes.labelsize": 19, "xtick.labelsize": 17, "ytick.labelsize": 17})
    fig, ax = plt.subplots(figsize=(11, 6.4))

    xf, yf = steps(full["front"])
    ax.fill_between(xf, REF_L, yf, step="post", color=FULL_FILL, lw=0, zorder=1)
    ax.step(xf, yf, where="post", color=FULL_LINE, lw=2, ls=(0, (5, 3)), zorder=6)

    grid = np.unique(np.r_[[p[0] for p in pub], [p[0] for p in allf], REF_A])
    fp, fa = evaluate(pub, grid), evaluate(allf, grid)
    fp[-1], fa[-1] = fp[-2], fa[-2]
    ax.fill_between(grid, REF_L, fp, step="post", color=PUB_FILL, lw=0, zorder=2)
    ax.fill_between(grid, fp, fa, step="post", color=B_PURPLE, lw=0, zorder=3)
    ax.step(grid, fp, where="post", color=PUB_LINE, lw=1.2, zorder=3)

    xa, ya = steps(ta["front"])
    ax.fill_between(xa, REF_L, ya, step="post", color=A_FILL, alpha=0.55, lw=0, zorder=4)
    ax.step(xa, ya, where="post", color=A_BLUE, lw=3, zorder=5)

    xb, yb = steps(base["points"])
    ax.step(xb, yb, where="post", color=PROXIMA, lw=2.6, ls=(0, (4, 2)), zorder=7)
    bp = np.array(base["points"])
    ax.scatter(bp[:, 0], bp[:, 1], s=70, color=PROXIMA, edgecolor="white", linewidth=1.2, zorder=8)
    ax.plot(REF_A, REF_L, marker="x", ms=11, mew=2.4, color=INK, clip_on=False, zorder=9)

    ax.annotate(f"Track B adds +{tb['hv_public_plus_ours'] - N['public_nfp3_4x4']['hv']:.1f},\nmostly at A 14–20",
                xy=(16.3, 18.15), xytext=(17.9, 22.3), fontsize=16.5, color=INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=1.3, shrinkB=1), zorder=10)

    ax.set(xlim=(5.3, 20.6), ylim=(REF_L - 0.8, 34.5),
           xlabel="Aspect ratio A   (lower = more compact)", ylabel=f"{LGB}   (higher = simpler coils)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([6, 8, 10, 12, 14, 16, 18, 20])
    handles = [
        (Line2D([], [], color=FULL_LINE, lw=2, ls=(0, (5, 3))), f"Full leaderboard front, all resolutions   {full['hv']:.1f}"),
        (Patch(facecolor=PUB_FILL, edgecolor=PUB_LINE), f"Public designs, 3 field periods, 4×4   {N['public_nfp3_4x4']['hv']:.1f}"),
        (Patch(facecolor=B_PURPLE), f"+ Track B's new designs   {tb['hv_public_plus_ours']:.1f}"),
        (Patch(facecolor=A_FILL, edgecolor=A_BLUE, lw=2.5), f"Track A, from the dataset only   {ta['hv']:.1f}"),
        (Line2D([], [], color=PROXIMA, lw=2.6, ls=(0, (4, 2)), marker="o", ms=8, mec="white"),
         f"Proxima's ALM-NGOpt entry   {base['hv']:.1f}"),
    ]
    ax.legend([h for h, _ in handles], [l for _, l in handles], loc="upper left", fontsize=15.5,
              frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=2.0, borderpad=0.6,
              title="Hypervolume", title_fontsize=15.5, alignment="left")
    print(f"Track A {ta['hv']:.2f} ({ta['designs']} designs, {ta.get('source', '')}); Track B {tb['hv_public_plus_ours']:.2f}; "
          f"full {full['hv']:.2f}; Proxima {base['hv']:.2f}")
    save(fig, "hv_combined")


if __name__ == "__main__":
    main()
