"""The trade-off in pictures: three plasma shapes along the combined front.

Each shape is drawn from its Fourier boundary (R = sum r_cos cos(m theta - n nfp phi),
Z = sum z_sin sin(...)) in standard form, so all three share one scale (major radius 1):
a lower aspect ratio is a fatter, more compact torus. Below them, the combined front, with
each design marked.

    python scripts/poster/fig_shapes.py
"""

from __future__ import annotations

import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from style import INK, INK2, LGB, OUT, PUBLIC_LINE, ROOT, TRACK_B, evaluate, save

sys.path[:0] = [str(ROOT / "scripts" / "seeded"), str(ROOT / "scripts")]
from families import load as load_public  # noqa: E402
from screen import load_table  # noqa: E402
from shapes import from_vector  # noqa: E402

N = json.loads((OUT / "numbers.json").read_text())


def surface(b: dict, n_theta: int = 72, n_phi: int = 300):
    rc, zs, nfp = np.array(b["r_cos"]), np.array(b["z_sin"]), b["n_field_periods"]
    M, T = rc.shape; h = (T - 1) // 2
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, n_theta), np.linspace(0, 2 * np.pi, n_phi), indexing="ij")
    R, Z = np.zeros_like(th), np.zeros_like(th)
    for m in range(M):
        for j in range(T):
            ang = m * th - (j - h) * nfp * ph
            R += rc[m, j] * np.cos(ang); Z += zs[m, j] * np.sin(ang)
    return R * np.cos(ph), R * np.sin(ph), Z


def pick() -> list[dict]:
    """a: the most compact public design; b: the ML-screened strict-novelty design (>= 0.01 from every
    public design) that rises furthest above the public 4x4 front at A 9.5-13; c: our highest L_gradB."""
    pub = load_public()
    i0 = np.argmin(pub["A"])
    rows = list(csv.DictReader((OUT / "track_b_novel_passes.csv").open()))
    pubf = N["public_nfp3_4x4"]["front"]
    margin = lambda r: float(r["L_gradB"]) - evaluate(pubf, [float(r["aspect_ratio"])])[0]  # noqa: E731
    mid = max((r for r in rows if r["method_group"] == "ML-screened runs" and float(r["novelty_all_res"]) >= 0.01
               and 9.5 <= float(r["aspect_ratio"]) <= 13 and margin(r) > 0), key=margin)
    top = max(rows, key=lambda r: float(r["L_gradB"]))
    T = load_table(); idx = {i: k for k, i in enumerate(T["id"].astype(str))}
    src = {"ML-screened runs": "ML-screened run", "no-ML surface batch": "No-ML blend batch",
           "unscreened runs (random / nearest-first)": "Unscreened run"}
    out = [{"title": "Most compact public design", "who": "public", "A": float(pub["A"][i0]),
            "L": float(pub["L"][i0]), "b": from_vector(pub["X"][i0]), "note": "Public design, 4×4 modes"}]
    for r, t in ((mid, "Ours: above the public front"), (top, "Ours: highest " + LGB)):
        out.append({"title": t, "who": "ours", "A": float(r["aspect_ratio"]), "L": float(r["L_gradB"]),
                    "b": from_vector(T["X"][idx[r["id"]]]), "id": r["id"],
                    "note": f"{src[r['method_group']]}, {float(r['novelty_all_res']):.2g} from public"})
    return out


def main() -> None:
    designs = pick()
    fig = plt.figure(figsize=(10.6, 5.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.12, wspace=0.0)
    ls = LightSource(azdeg=225, altdeg=40)
    for k, d in enumerate(designs):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        X, Y, Z = surface(d["b"])
        col = "#b9b9b9" if d["who"] == "public" else "#6aabf1"
        ax.plot_surface(X, Y, Z, color=col, shade=True, lightsource=ls, linewidth=0, edgecolor="none",
                        antialiased=False, rcount=72, ccount=300, rasterized=True)
        lim = 1.45
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim / 2.2, lim / 2.2))
        ax.set_box_aspect((1, 1, 1 / 2.2), zoom=1.75)
        ax.view_init(elev=38, azim=-60)
        ax.set_axis_off()
        ax.set_title(f"{'abc'[k]}   {d['title']}\nA {d['A']:.2f},  {LGB} {d['L']:.2f}\n{d['note']}", fontsize=10.5,
                     loc="center", fontweight="normal", pad=-24, linespacing=1.3)

    ax = fig.add_subplot(gs[1, :])
    pubf, allf = np.array(N["public_nfp3_4x4"]["front"]), np.array(N["track_b"]["front_with_ours"])
    ax.step(np.r_[pubf[:, 0], 20], np.r_[pubf[:, 1], pubf[-1, 1]], where="post", color=PUBLIC_LINE, lw=1.4,
            label="Public front (3 field periods, 4×4 modes)")
    ax.step(np.r_[allf[:, 0], 20], np.r_[allf[:, 1], allf[-1, 1]], where="post", color=TRACK_B, lw=1.4,
            label="With our new designs", zorder=3)
    for k, d in enumerate(designs):
        c = PUBLIC_LINE if d["who"] == "public" else TRACK_B
        ax.scatter(d["A"], d["L"], s=60, color=c, edgecolor=c, linewidth=0, zorder=5)
        ax.annotate("abc"[k], (d["A"], d["L"]), xytext=(-12, 6), textcoords="offset points", fontsize=11,
                    fontweight="bold", color=INK)
    ax.set(xlim=(6.5, 20.3), ylim=(3, 21), xlabel="Aspect ratio A   (lower = more compact)",
           ylabel=f"{LGB}  (higher = simpler coils)")
    ax.legend(loc="lower right", handlelength=1.6)
    ax.text(0.0, -0.3, "All three at one scale (major radius 1): lower A is a fatter torus. Higher-resolution public designs "
            "(not shown) reach higher " + LGB + " at most A.", transform=ax.transAxes, fontsize=9, color=INK2)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for d in designs:
        print(f"{d['title']}: A {d['A']:.3f}, L {d['L']:.3f} {d.get('id', '')} {d['note']}")
    save(fig, "front_shapes")


if __name__ == "__main__":
    main()
