"""Hypervolume figures: where each track adds area, shaded.

  hv_track_b      public NFP-3 4x4 front, and the area our new designs add (whole + zoom)
  hv_track_a      Track A's front against the paper's baseline, area gained and lost
  hv_scoreboard   the hypervolumes, grouped by starting point, with the full public front

Reads results/poster/numbers.json (scripts/poster/poster_numbers.py). Headline novelty is
against public designs at every resolution (>= 0.003).

    python scripts/poster/fig_hypervolume.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from style import (INK, INK2, INK3, LGB, OUT, PUBLIC_FILL, PUBLIC_LINE, REF_A, REF_L, TRACK_A,
                   TRACK_A_LIGHT, TRACK_B, evaluate, save)

N = json.loads((OUT / "numbers.json").read_text())
PUB = N["public_nfp3_4x4"]["front"]
ALL = N["track_b"]["front_with_ours"]
TB = N["track_b"]["d_all_0.003"]
CTX = N["context"]
BY = N["track_b"]["by_method"]


def grid(*fronts) -> np.ndarray:
    return np.unique(np.r_[[p[0] for f in fronts for p in f], REF_A])


def area_between(xs, lo, hi) -> float:
    return float(np.sum(np.diff(xs) * np.clip(hi - lo, 0, None)[:-1]))


def region(ax, xs, lo, hi, **kw):
    ax.fill_between(xs, lo, hi, step="post", linewidth=0, **kw)


def step_line(ax, xs, ys, **kw):
    ax.step(xs, ys, where="post", **kw)


def track_b() -> None:
    xs = grid(PUB, ALL)
    fp, fa = evaluate(PUB, xs), evaluate(ALL, xs)
    fp[-1], fa[-1] = fp[-2], fa[-2]
    gain = area_between(xs, fp, fa)
    hv_pub = N["public_nfp3_4x4"]["hv"]
    assert abs(hv_pub + gain - TB["hv_public_plus_ours"]) < 1e-6, (hv_pub + gain, TB["hv_public_plus_ours"])
    zoom = (13.3, 20.15, 16.9, 20.25)
    zx = xs >= 13.4
    share = area_between(xs[zx], fp[zx], fa[zx]) / gain
    print(f"gain {gain:.3f}; A >= 13.4: {share:.0%}")

    fig = plt.figure(figsize=(10.6, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=0.2)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax in (a, b):
        region(ax, xs, np.full_like(xs, REF_L), fp, color=PUBLIC_FILL)
        region(ax, xs, fp, fa, color=TRACK_B)
        step_line(ax, xs, fp, color=PUBLIC_LINE, lw=1.0)

    # (a) whole front
    a.set(xlim=(6.4, 20.6), ylim=(REF_L - 0.6, 21.2), xlabel="Aspect ratio A   (lower = more compact)",
          ylabel=f"{LGB}   (higher = simpler coils)")
    a.set_xticks([7.5, 10, 12.5, 15, 17.5, 20])
    a.plot(REF_A, REF_L, marker="x", ms=7, mew=1.6, color=INK, clip_on=False, zorder=5)
    a.annotate("reference point\n(A 20, " + LGB + " −1)", (REF_A, REF_L), xytext=(-8, 10), textcoords="offset points",
               ha="right", va="bottom", fontsize=9.5, color=INK2)
    a.text(14.6, 6.2, f"Public designs\nHV {hv_pub:.1f}", ha="center", va="center", fontsize=11.5, color=INK2)
    a.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False,
                          ec=INK, lw=0.9, ls=(0, (3, 2)), zorder=6))
    a.text(zoom[0] + 0.05, zoom[3] + 0.15, "b", ha="left", va="bottom", fontsize=11, fontweight="bold")
    a.text(6.8, 20.4, f"Our new designs\nadd +{gain:.1f} HV", fontsize=12, fontweight="bold", va="top", linespacing=1.15)
    a.text(6.8, 17.55, f"{hv_pub:.1f} → {TB['hv_public_plus_ours']:.1f}", fontsize=11, color=INK2, va="top")
    a.set_title("a   The whole front", loc="left")

    # (b) zoom on the high-A end, with our front-improving designs as dots
    b.set(xlim=zoom[:2], ylim=zoom[2:], xlabel="Aspect ratio A")
    imp = np.array([p for p in ALL if p not in PUB and p[0] >= zoom[0]])
    b.scatter(imp[:, 0], imp[:, 1], s=22, color=TRACK_B, edgecolor="white", linewidth=0.8, zorder=5, clip_on=False)
    best = imp[np.argmax(evaluate(ALL, imp[:, 0]) - evaluate(PUB, imp[:, 0]))]
    b.annotate(f"largest gain in this window: A {best[0]:.2f}, {LGB} {best[1]:.2f}\n(best public 4×4 design here: "
               f"{evaluate(PUB, [best[0]])[0]:.2f})", best, xytext=(14.0, 19.75), fontsize=9.5, color=INK,
               va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=4))
    b.text(17.4, 17.25, "public front", fontsize=9.5, color=INK2, ha="center")
    b.text(0.98, 0.04, f"{share:.0%} of the added area is in this window", transform=b.transAxes,
           ha="right", fontsize=9.5, color=INK2)
    b.set_title("b   Zoom: A 13.4–20, where most area was added", loc="left")

    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=PUBLIC_FILL, ec=PUBLIC_LINE),
                        Rectangle((0, 0), 1, 1, color=TRACK_B)],
               labels=[f"{N['public_nfp3_4x4']['designs']:,} public designs (3 field periods, 4×4 modes)",
                       "Added by our new passing designs"],
               loc="upper left", bbox_to_anchor=(0.075, 1.04), ncol=2, handlelength=1.2, columnspacing=2.0)
    nfp3, full = CTX["public_nfp3_all_res"], CTX["full_public_front"]
    shares = {k: v["share_of_added_area_on_front"] for k, v in BY.items()}
    fig.text(0.075, -0.075,
             f"Who set the new front: one no-ML batch of blends {shares['no-ML surface batch']:.0%} of the added area, "
             f"ML-screened runs {shares['ML-screened runs']:.0%}, unscreened runs {shares['unscreened runs (random / nearest-first)']:.0%}.\n"
             f"Scope: the 4×4 design space. Against 3-field-period public designs at every resolution (HV {nfp3['hv']:.1f}) we add "
             f"+{nfp3['hv_with_ours'] - nfp3['hv']:.2f}; against the full leaderboard front ({full['hv']:.1f}), "
             f"{full['hv_with_ours'] - full['hv']:.0f}.",
             fontsize=9.5, color=INK2, linespacing=1.45, va="top")
    save(fig, "hv_track_b")


def track_a() -> None:
    base, ta = N["paper_baseline"], N["track_a"]
    xs = grid(base["points"], ta["front"])
    fb, ft = evaluate(base["points"], xs), evaluate(ta["front"], xs)
    fb[-1], ft[-1] = fb[-2], ft[-2]
    won, lost = area_between(xs, fb, ft), area_between(xs, ft, fb)
    assert abs(base["hv"] + won - lost - ta["hv"]) < 1e-6

    fig, ax = plt.subplots(figsize=(5.6, 4.7))
    region(ax, xs, np.full_like(xs, REF_L), np.minimum(fb, ft), color=TRACK_A_LIGHT)
    region(ax, xs, fb, np.maximum(fb, ft), color=TRACK_A)
    ax.fill_between(xs, ft, np.maximum(fb, ft), step="post", facecolor="none", edgecolor=INK3,
                    hatch="////", linewidth=0)
    step_line(ax, xs, ft, color=TRACK_A, lw=1.2)
    step_line(ax, xs, fb, color=INK, lw=1.3, ls=(0, (4, 2)))
    bp = np.array(base["points"])
    ax.scatter(bp[:, 0], bp[:, 1], s=34, color=INK, edgecolor="white", linewidth=1, zorder=5)
    ax.plot(REF_A, REF_L, marker="x", ms=7, mew=1.6, color=INK, clip_on=False, zorder=5)
    ax.set(xlim=(6.4, 20.6), ylim=(REF_L - 0.6, 22.4), xlabel="Aspect ratio A   (lower = more compact)",
           ylabel=f"{LGB}   (higher = simpler coils)")
    ax.set_xticks([7.5, 10, 12.5, 15, 17.5, 20])
    ax.text(7.0, 21.9, f"Track A: {ta['designs']:,} designs, HV {ta['hv']:.2f}\n"
            f"Paper's baseline: {base['feasible']} designs, HV {base['hv']:.2f}", fontsize=10.5, va="top", color=INK)
    ax.annotate(f"+{won:.2f} gained", xy=(16.5, 13.5), xytext=(17.3, 18.2), fontsize=10.5, fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate(f"−{lost:.2f} lost", xy=(8.55, 3.5), xytext=(8.4, 11.0), fontsize=10.5, fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=TRACK_A),
                       Rectangle((0, 0), 1, 1, fc="white", ec=INK3, hatch="////"),
                       Rectangle((0, 0), 1, 1, fc=TRACK_A_LIGHT, ec=TRACK_A, lw=0.8),
                       plt.Line2D([], [], color=INK, ls=(0, (4, 2)), marker="o", ms=5)],
              labels=["Track A beats the baseline", "Baseline beats Track A", "Both cover",
                      "Paper's baseline (ALM-NGOpt)"],
              loc="lower right", bbox_to_anchor=(1.0, 0.06), handlelength=1.4, fontsize=9.5)
    ax.set_title(f"Track A vs the paper's baseline: net +{ta['hv'] - base['hv']:.2f} HV", loc="left")
    print(f"Track A: +{won:.2f} gained, -{lost:.2f} lost")
    save(fig, "hv_track_a")


def scoreboard() -> None:
    hv_pub, base, ta = N["public_nfp3_4x4"]["hv"], N["paper_baseline"]["hv"], N["track_a"]["hv"]
    full = CTX["full_public_front"]["hv"]
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    groups = [("Starting from no feasible designs (Track A)", [
                  ("Paper's baseline (ALM-NGOpt)", base, INK, f"{N['paper_baseline']['feasible']} designs", None),
                  ("Track A", ta, TRACK_A, f"{N['track_a']['designs']:,} designs", None)]),
              ("Starting from 8,074 public designs, 3 field periods, 4×4 modes (Track B)", [
                  ("Public designs", hv_pub, "#bdbdbd", "8,074 designs from 9 teams", None),
                  ("Public + Track B", TB["hv_public_plus_ours"], "#bdbdbd", f"{TB['novel_passes']:,} new designs added",
                   TB["hv_public_plus_ours"] - hv_pub)])]
    y = 0.0
    for title, rows in groups:
        ax.text(-118, y + 0.05, title, fontsize=10.5, fontweight="bold", va="center", color=INK)
        y -= 0.75
        for lab, v, c, note, add in rows:
            if add is None:
                ax.barh(y, v, height=0.55, color=c)
            else:
                ax.barh(y, v - add, height=0.55, color=c)
                ax.barh(y, add, left=v - add, height=0.55, color=TRACK_B)
            ax.text(v + 2.5, y, f"{v:.1f}" + (f"  (+{add:.1f})" if add else ""), va="center", fontsize=10.5,
                    fontweight="bold")
            ax.text(-4, y + 0.1, lab, ha="right", va="center", fontsize=10.5)
            ax.text(-4, y - 0.2, note, ha="right", va="center", fontsize=9, color=INK3)
            y -= 0.7
        y -= 0.25
    ax.axvline(full, color=INK2, lw=1.0, ls=(0, (3, 2)))
    ax.text(full - 2, 0.05, f"Full public leaderboard front\n(all resolutions, 3–5 field periods): {full:.1f}",
            ha="right", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, 300); ax.set_ylim(y + 0.3, 0.45)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hypervolume (higher is better)")
    save(fig, "hv_scoreboard")


if __name__ == "__main__":
    track_b()
    track_a()
    scoreboard()
