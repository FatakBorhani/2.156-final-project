"""One look for every poster and report figure.

Colors follow the entity, the same in every figure:
  TRACK_B  blue    our designs from the public designs (Track B), and the ML screen
  TRACK_A  orange  Track A's designs (from the dataset)
  CONTROL  aqua    the no-ML distance-only control (nearest-first)
  PUBLIC   grays   public leaderboard designs, and no-ML random picks
  INK      near-black: the paper's baseline, and text
The three hues are the first three slots of a CVD-validated categorical palette (all pairs pass).
Orange and aqua sit below 3:1 contrast on white, so they are always direct-labeled.

Figures are drawn at their print size (inches) with 11-12 pt text. Use the PDF for the poster
and report (vector, editable text); the 300-dpi PNG is for slides and previews.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "poster"

TRACK_B, TRACK_B_LIGHT = "#257de0", "#cce3fd"
TRACK_A, TRACK_A_LIGHT = "#f47230", "#fcd9c4"
CONTROL = "#00b894"
SCREEN = "#1757ac"        # the ML screen arm: a darker step of the Track B blue
PUBLIC_FILL, PUBLIC_LINE, RANDOM = "#e4e4e4", "#8c8c8c", "#9a9a9a"
INK, INK2, INK3, GRID = "#191919", "#555555", "#8a8a8a", "#ececec"

REF_A, REF_L = 20.0, -1.0   # benchmark 3's hypervolume reference point

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],      # Arial has real bold faces; DejaVu fills missing glyphs
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.default": "regular",
})

LGB = "L$_{\\nabla B}$"          # the buildability objective, typeset once


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"wrote results/poster/{name}.pdf/.png")


def evaluate(points: list[list[float]], xs):
    """Best L among points with A <= x (REF_L where none), for each x."""
    import numpy as np
    p = np.array(points, float)
    best = np.maximum.accumulate(p[:, 1])
    i = np.searchsorted(p[:, 0], xs, side="right") - 1
    return np.where(i >= 0, best[np.clip(i, 0, None)], REF_L)
