"""Does the ML screen help? Equal-budget arms, 3 seeds each, with a no-ML distance-only control.

  screen_yield_gain   new passing designs per 100 simulations, and front gain, per arm
  score_vs_sims       front gain as simulations accumulate (mean of 3 seeds, range shaded)

Front gain = hypervolume the run adds beyond the front every arm started from (public designs
plus the shared designs from surface.py's no-ML batch of blends). Novelty is against public designs at every resolution.
Reads results/poster/numbers.json.

    python scripts/poster/fig_screen.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from style import CONTROL, INK, INK2, OUT, RANDOM, SCREEN, save

N = json.loads((OUT / "numbers.json").read_text())
RUNS = defaultdict(list)
for k, v in N["runs"].items():
    RUNS[re.sub(r"^loop_|_s\d+$", "", k)].append(v)

ARMS = {"random": ("Random picks (no ML)", RANDOM), "nearest": ("Nearest-first (no ML)", CONTROL),
        "screen": ("ML screen (boosted trees)", SCREEN)}
HATCH = {"random": "////"}
GROUPS = [  # title, run prefix, novelty threshold, arms, budget note
    ("Ordinary blends", "b60", 0.003, ["random", "screen"], "≥ 0.003 new"),
    ("Wider blends", "w60", 0.003, ["random", "screen"], "≥ 0.003 new"),
    ("Strict novelty", "s60", 0.01, ["random", "nearest", "screen"], "≥ 0.01 new"),
]
KEY = "d_all"


def per_run(prefix: str, arm: str, th: float, what: str, key: str = KEY) -> np.ndarray:
    rs = RUNS[f"{prefix}_{arm}"]
    assert len(rs) == 3, (prefix, arm, len(rs))
    if what == "yield":
        return np.array([100 * r[f"novel_{th}_{key}"] / r["sims"] for r in rs])
    return np.array([r[f"gain_from_start_{th}_{key}"] for r in rs])


def bar(ax, x, h, arm):
    lab, col = ARMS[arm]
    if arm in HATCH:
        ax.bar(x, h, width=0.7, facecolor="#d4d4d4", edgecolor="#8a8a8a", hatch=HATCH[arm], lw=0, zorder=2)
    else:
        ax.bar(x, h, width=0.7, color=col, zorder=2)


def bars() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"wspace": 0.28})
    specs = [("yield", "New passing designs per 100 simulations", "a   More new passing designs per simulation"),
             ("gain", "Front gain (hypervolume added)", "b   ...but no clear gain in front over no-ML picks")]
    for ax, (what, ylab, title) in zip(axes, specs):
        x0, ticks, labels = 0.0, [], []
        for title_g, prefix, th, arms, note in GROUPS:
            xs = x0 + np.arange(len(arms)) * 0.82
            base = per_run(prefix, "random", th, what).mean()
            for x, arm in zip(xs, arms):
                v = per_run(prefix, arm, th, what)
                lab, col = ARMS[arm]
                bar(ax, x, v.mean(), arm)
                ax.scatter(np.full(3, x) + np.array([-0.16, 0, 0.16]), v, s=14, color=INK, alpha=0.75, zorder=3,
                           linewidth=0)
                top = max(v.max(), v.mean())
                txt = f"{v.mean():.0f}" if what == "yield" else f"{v.mean():.2f}"
                if arm != "random" and base > 0 and what == "yield":
                    txt += f"\n×{v.mean() / base:.1f}"
                ax.text(x, top + (2 if what == "yield" else 0.025), txt, ha="center", va="bottom", fontsize=9.5,
                        color=INK, linespacing=1.05)
            ticks.append(xs.mean()); labels.append(f"{title_g}\n({note})")
            x0 = xs[-1] + 1.35
        ax.set_xticks(ticks, labels, fontsize=9.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        ax.set_ylim(0, 112 if what == "yield" else 0.86)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#d4d4d4", edgecolor="#8a8a8a", hatch="////", lw=0)
               if a in HATCH else plt.Rectangle((0, 0), 1, 1, color=c) for a, (_, c) in ARMS.items()]
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=4, color=INK, alpha=0.75))
    fig.legend(handles, [l for l, _ in ARMS.values()] + ["one seed"], loc="upper left",
               bbox_to_anchor=(0.07, 1.06), ncol=4, handlelength=1.1, columnspacing=1.6)
    y4 = {a: per_run("s60", a, 0.01, "yield", "d4").mean() for a in ("random", "nearest", "screen")}
    fig.text(0.07, -0.05,
             "Bars: mean of 3 seeds; ×: relative to random picks at the same budget (293–300 simulations per run; 480 for wider blends).\n"
             "Front gain: hypervolume added beyond the front every arm started from (public 4×4 designs + the shared no-ML batch of\n"
             "blends: 59 designs, 15 for strict novelty). Novelty: distance to the nearest public design at any resolution. With the 4×4-only\n"
             f"novelty the strict runs selected on: screen {y4['screen']:.0f}, nearest-first {y4['nearest']:.0f}, random {y4['random']:.0f} per 100 sims "
             f"(screen vs nearest-first ×{y4['screen'] / y4['nearest']:.2f}).",
             fontsize=9, color=INK2, linespacing=1.4, va="top")
    save(fig, "screen_yield_gain")


def curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), sharey=False, gridspec_kw={"wspace": 0.3})
    for ax, (title_g, prefix, th, arms, note) in zip(axes, GROUPS):
        label_y = {}
        for arm in arms:
            rs = RUNS[f"{prefix}_{arm}"]
            curves_ = [np.array(r[f"curve_{th}_{KEY}"]) for r in rs]
            n = min(len(c) for c in curves_)
            sims = np.array([c[:n, 0] for c in curves_]).mean(axis=0)
            g = np.array([c[:n, 2] for c in curves_])
            lab, col = ARMS[arm]
            c = "#8a8a8a" if arm == "random" else col
            ax.plot(sims, g.mean(axis=0), color=c, lw=2, label=lab, ls=(0, (4, 2)) if arm == "random" else "-")
            off = {"random": -0.018, "nearest": 0.0, "screen": 0.018}[arm] * sims[-1]
            ax.plot([sims[-1] + off] * 2, [g[:, -1].min(), g[:, -1].max()], color=c, lw=3.5, alpha=0.4, solid_capstyle="butt")
            label_y[arm] = (sims[-1], g.mean(axis=0)[-1], lab.split(" (")[0], c)
        ax.set_title(f"{title_g} ({note})", loc="left", fontsize=11)
        lo, hi = ax.get_ylim(); gap = 0.07 * (hi - lo); last = -np.inf
        for arm in sorted(label_y, key=lambda a: label_y[a][1]):
            x, y, lab, c = label_y[arm]; y = max(y, last + gap); last = y
            ax.text(x * 1.05, y, lab, fontsize=9.5, va="center", color=c, fontweight="bold")
        ax.set_xlabel("Simulations")
        top = 480 if prefix == "w60" else 300
        ax.set_xlim(0, top * 1.42); ax.set_xticks(np.linspace(0, top, 4 if top == 300 else 4))
        ax.yaxis.grid(True); ax.set_axisbelow(True)
    axes[0].set_ylabel("Front gain (HV)")
    fig.text(0.07, -0.08, "Mean of 3 seeds; the bar at the end of each line spans the seeds. Equal budget within each panel "
             "(within 2.5%); y-scales differ between panels.", fontsize=9, color=INK2)
    save(fig, "score_vs_sims")


if __name__ == "__main__":
    bars()
    curves()
