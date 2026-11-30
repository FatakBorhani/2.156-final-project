"""What 'new' means: how far our passing designs sit from the nearest public design, and what
that distance looks like.

  a  histogram of novelty (RMS surface distance to the nearest public design at any
     resolution, in units of major radius) for all our new passing designs
  b  cross-sections of a strict-novelty design (>= 0.01) over its nearest public design,
     at the start and the middle of a field period

    python scripts/poster/fig_novelty.py
"""

from __future__ import annotations

import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

from style import INK, INK2, OUT, PUBLIC_LINE, ROOT, TRACK_B, save

sys.path[:0] = [str(ROOT / "scripts" / "seeded"), str(ROOT / "scripts")]
from families import load as load_public  # noqa: E402
from screen import load_table  # noqa: E402
from shapes import from_vector  # noqa: E402

N = json.loads((OUT / "numbers.json").read_text())
DESIGN = "pert-739461053c19"     # the ML-screened strict-novelty design shown in front_shapes (b)


def section(b: dict, phi: float, n: int = 400):
    rc, zs, nfp = np.array(b["r_cos"]), np.array(b["z_sin"]), b["n_field_periods"]
    M, T = rc.shape; h = (T - 1) // 2
    th = np.linspace(0, 2 * np.pi, n)
    R, Z = np.zeros(n), np.zeros(n)
    for m in range(M):
        for j in range(T):
            ang = m * th - (j - h) * nfp * phi
            R += rc[m, j] * np.cos(ang); Z += zs[m, j] * np.sin(ang)
    return R, Z


def main() -> None:
    rows = list(csv.DictReader((OUT / "track_b_novel_passes.csv").open()))
    d = np.array([float(r["novelty_all_res"]) for r in rows])
    T, pub = load_table(), load_public()
    idx = {i: k for k, i in enumerate(T["id"].astype(str))}
    x = T["X"][idx[DESIGN]]
    dist, j = NearestNeighbors(n_neighbors=1).fit(pub["X"]).kneighbors(x[None])
    ours, near = from_vector(x), from_vector(pub["X"][j[0, 0]])
    row = next(r for r in rows if r["id"] == DESIGN)

    fig = plt.figure(figsize=(10.6, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.3)
    a = fig.add_subplot(gs[0])
    bins = np.arange(0.003, 0.0205, 0.0005)
    a.hist(np.clip(d, None, 0.02), bins=bins, color=TRACK_B, edgecolor="white", linewidth=0.6)
    for t, lab in ((0.003, "novel"), (0.01, "strict")):
        a.axvline(t, color=INK, lw=1, ls=(0, (3, 2)))
        a.text(t + 0.0002, a.get_ylim()[1] * 0.96, lab, fontsize=9.5, color=INK, va="top")
    a.set(xlabel="Distance to the nearest public design\n(RMS, fraction of major radius)", ylabel="Our new passing designs")
    a.set_title("a   Most sit just past the line", loc="left", fontsize=11.5)
    a.text(0.98, 0.62, f"{len(d):,} designs\nmedian {np.median(d):.4f}\n{(d >= 0.01).sum():,} at ≥ 0.01",
           transform=a.transAxes, ha="right", va="top", fontsize=9.5, color=INK2)
    a.yaxis.grid(True); a.set_axisbelow(True)

    nfp = ours["n_field_periods"]
    axes = []
    for k, (phi, lab) in enumerate(((0.0, "start of a field period"), (np.pi / nfp, "middle of a field period"))):
        ax = fig.add_subplot(gs[k + 1]); axes.append(ax)
        R0, Z0 = section(near, phi); R1, Z1 = section(ours, phi)
        ax.plot(R0, Z0, color=PUBLIC_LINE, lw=2.6, label="nearest public design")
        ax.plot(R1, Z1, color=TRACK_B, lw=1.3, label="our design")
        ax.set(xlim=(0.72, 1.14), ylim=(-0.21, 0.21), aspect="equal", xlabel="R / major radius")
        ax.set_xticks([0.8, 0.9, 1.0, 1.1]); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
        ax.set_ylabel("Z / major radius" if k == 0 else "")
        ax.set_title(lab, loc="center", fontsize=10, fontweight="normal", color=INK2)
        ax.tick_params(labelsize=9)
    fig.text(axes[0].get_position().x0 - 0.035, a.get_position().y1 + 0.035,
             f"b   What {float(row['novelty_all_res']):.3f} looks like: a strict-novelty design", fontsize=11.5,
             fontweight="bold", va="bottom")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.72, 0.04), ncol=2,
               fontsize=9.5)
    fig.text(axes[0].get_position().x0 - 0.035, -0.02,
             f"{DESIGN}: A {float(row['aspect_ratio']):.2f}, from an ML-screened run; both drawn at major radius 1.",
             fontsize=9, color=INK2)
    print(f"{DESIGN}: d_all {row['novelty_all_res']}, d4 to the drawn neighbour {dist[0, 0]:.4f}")
    save(fig, "novelty")


if __name__ == "__main__":
    main()
