"""Method diagram: the two tracks, with the ML steps filled and the non-ML steps outlined.

Track B: the screen is one branch; the control arms (random picks, nearest-first) skip it, and
generators were tried as a side input. Track A: the non-ML finisher and ladders produced every
feasible design; ML entered upstream (VAE-step search) and as generated starts.

    python scripts/poster/fig_pipeline.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import INK, INK2, INK3, LGB, OUT, TRACK_A, TRACK_A_LIGHT, TRACK_B, TRACK_B_LIGHT, save

N = json.loads((OUT / "numbers.json").read_text())
TB = N["track_b"]["d_all_0.003"]
SIMS = N["track_b"]["simulations"]


def box(ax, x, y, w, h, title, body, ml=False, color=INK, light="white", result=False, dashed=False):
    fc = light if ml else "white"
    ec = color if (ml or result) else "#b5b5b5"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec,
                                lw=1.6 if (ml or result) else 1.0, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + 0.1, y + h - 0.12, title, fontsize=10.5, fontweight="bold", va="top", color=INK)
    ax.text(x + 0.1, y + h - 0.42, body, fontsize=9, va="top", color=INK2, linespacing=1.3)
    if ml:
        ax.text(x + w - 0.08, y + h - 0.1, "ML", fontsize=8.5, fontweight="bold", color="white", va="top",
                ha="right", bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


def arrow(ax, x0, y0, x1, y1, rad=0.0, color=INK3, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.2, ls=ls,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main() -> None:
    W, H = 10.6, 7.3
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
    w, h, gap = 1.9, 1.3, 0.25
    xs = [0.1 + i * (w + gap) for i in range(5)]

    # Track B (top)
    yb = 4.0
    ax.text(0.1, 7.05, "Track B: start from the public designs", fontsize=12.5, fontweight="bold", va="center")
    box(ax, xs[1], 5.75, w, 0.95, "Generators", "VAE, Gaussian mixture,\ndiffusion: tried, all worse", ml=True,
        color=TRACK_B, light=TRACK_B_LIGHT, dashed=True)
    arrow(ax, xs[1] + w / 2, 5.75, xs[1] + w / 2, yb + h, color=INK3, ls=(0, (3, 2)))
    box(ax, xs[0], yb, w, h, "Public designs", "8,074 passing designs\nfrom 9 teams\n(3 field periods, 4×4)")
    box(ax, xs[1], yb, w, h, "Propose (no ML)", "Blend two designs, or\nstep along nearby ones;\nkeep if ≥ 0.003 from\nevery public design")
    box(ax, xs[2], yb, w, h, "Screen", "Boosted trees predict\ncrash, pass and " + LGB + ";\nsimulate the 60 with the\nbest expected front gain",
        ml=True, color=TRACK_B, light=TRACK_B_LIGHT)
    box(ax, xs[3], yb, w, h, "Simulate", "Official scorer\n(VMEC++, high fidelity)\n~75 s per design\n" +
        f"{SIMS['total']:,} (4×4 search)")
    box(ax, xs[4], yb, w, h, "New designs", f"{TB['novel_passes']:,} new passing\ndesigns ({N['track_b']['distinct_0.003']:,} distinct);\n"
        f"4×4 front +{TB['hv_public_plus_ours'] - N['public_nfp3_4x4']['hv']:.1f} HV", result=True, color=TRACK_B)
    for i in range(4):
        arrow(ax, xs[i] + w, yb + h / 2, xs[i + 1], yb + h / 2)
    arrow(ax, xs[3] + w / 2, yb + h, xs[2] + w / 2, yb + h, rad=0.45, color=TRACK_B)
    ax.text((xs[2] + xs[3] + w) / 2, yb + h + 0.62, "retrain every round", fontsize=9, color=INK2, ha="center")
    arrow(ax, xs[1] + w / 2, yb, xs[3] + w / 2, yb, rad=0.22, color=INK3, ls=(0, (3, 2)))
    ax.text((xs[1] + xs[3] + w) / 2, yb - 0.72, "control arms skip the screen: random picks, nearest-first (no ML)",
            fontsize=9, color=INK2, ha="center", va="center")

    # Track A (bottom)
    ya = 0.1
    ax.text(0.1, 2.65, "Track A: start from the dataset (no feasible designs)", fontsize=12.5, fontweight="bold",
            va="center")
    box(ax, xs[3], 1.72, w + 0.4, 0.95, "Generated starts", "cVAE, diffusion edits (Tests\n12, 15): opened new targets",
        ml=True, color=TRACK_A, light=TRACK_A_LIGHT, dashed=True)
    arrow(ax, xs[3] + w / 2, 1.72, xs[3] + w / 2, ya + h, color=INK3, ls=(0, (3, 2)))
    box(ax, xs[0], ya, w, h, "Dataset", "158k shapes;\nnone meets every\nbenchmark constraint")
    box(ax, xs[1], ya, w, h, "Search", "Surrogate-scored VAE\nsteps, cheap VMEC++\n(Tests 5–6)",
        ml=True, color=TRACK_A, light=TRACK_A_LIGHT)
    box(ax, xs[2], ya, w, h, "Finisher (no ML)", "Retuned ALM-NGOpt +\nhigh-fidelity correction\n(Tests 8–9): first\nfeasible design")
    box(ax, xs[3], ya, w, h, "Ladders (no ML)", "Step the A and " + LGB + "\ntargets, stretch, rerun\nthe finisher\n(Tests 10–22)")
    box(ax, xs[4], ya, w, h, "Feasible designs", f"{N['track_a']['designs']:,} designs,\nHV {N['track_a']['hv']:.1f}\n"
        f"(paper's baseline {N['paper_baseline']['hv']:.1f})", result=True, color=TRACK_A)
    for i in range(4):
        arrow(ax, xs[i] + w, ya + h / 2, xs[i + 1], ya + h / 2)
    save(fig, "pipeline")


if __name__ == "__main__":
    main()
