"""Knee-point figure: coil clearance per unit major radius (L_gradB / A) along Track A's front.

L_gradB is normalized by the minor radius a, so the absolute scale length is L_gradB * a
= (L_gradB / A) * R. At a fixed machine size R, L_gradB / A is the quantity that sets how
far the coils can sit from the plasma.
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/Users/leifakerley/Documents/Repo/2.156-final-project/"
OUT = R + "reports/final/figures/"
ink, muted, grid, blue = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": muted, "xtick.color": muted,
                     "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": ink})

rows = [r for r in json.load(open(R + "results/submissions/benchmark3_track_a_verify.json"))["rows"] if r["feasible"]]
rows.sort(key=lambda r: (r["aspect_ratio"], -r["L_gradB"]))
front, best = [], -np.inf
for r in rows:  # lower A and higher L_gradB are both better
    if r["L_gradB"] > best:
        front.append(r)
        best = r["L_gradB"]
A = np.array([r["aspect_ratio"] for r in front])
L = np.array([r["L_gradB"] for r in front])
ratio = L / A
for a in [9.25, 10, 11, 12, 13, 14, 16, 18, 19.9]:
    i = np.searchsorted(A, a, side="right") - 1
    print(f"A {A[i]:.2f}  L_gradB {L[i]:.2f}  L_gradB/A {ratio[i]:.3f}")

fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.axvspan(11, 12, color=grid, lw=0)
ax.step(A, ratio, where="post", color=blue, lw=2)
ax.plot(A, ratio, "o", color=blue, ms=2.5)
ax.text(11.5, 0.70, "knee", ha="center", fontsize=8, color=muted)
ax.set_xlabel("aspect ratio A (lower is more compact)")
ax.set_ylabel(r"$L_{\nabla B}\,/\,A$ (coil room per unit R)")
ax.set_xlim(9, 20.2)
ax.set_ylim(0.68, 1.02)
ax.grid(color=grid, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT + "knee.png", dpi=300)
print("front points:", len(front))

# poster version: sized to sit beside the front plot (5.45 x 4.0 in), poster-readable type
plt.rcParams.update({"font.size": 16})
fig, ax = plt.subplots(figsize=(5.45, 4.0))
ax.axvspan(11, 12, color=grid, lw=0)
ax.step(A, ratio, where="post", color=blue, lw=3)
ax.text(11.5, 0.705, "knee", ha="center", fontsize=15, color=muted)
ax.set_xlabel("aspect ratio A (lower = more compact)", fontsize=15)
ax.set_ylabel(r"$L_{\nabla B}\,/\,A$  (coil room per unit R)", fontsize=15)
ax.set_title("Coil room vs. compactness, Track A front", fontsize=16, loc="left", color=ink)
ax.set_xlim(9, 20.2)
ax.set_ylim(0.68, 1.02)
ax.grid(color=grid, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT + "knee_poster.png", dpi=300)
