"""The ML methods we tried and what each gave, as a poster figure and a report table.

Lift = the method's result / its comparator's (the simpler alternative: usually no ML), on the
row's own measure, oriented so that > 1 favours the method. Two markers where both exist:
  ●  the row's measure (new passing designs per 100 simulations for Track B; per row for Track A)
  ◇  front gain (hypervolume added)
Hollow markers: one or three trials, not seeded repeats.
Track B values are computed here from results/poster/numbers.json, the generator ledgers and
results/seeded/screen_compare.json. Track A values come from Leif's committed results
(results/feasibility_tests/), with the file and key under each row; they were checked against the
raw JSON on Nov 27 (two independent passes).

Writes results/poster/ml_methods_table{,_poster}.{pdf,png} and ml_methods_table.md.

    python scripts/poster/table_methods.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from style import CONTROL, INK, INK2, INK3, LGB, OUT, ROOT, SCREEN, TRACK_A, TRACK_B, save

N = json.loads((OUT / "numbers.json").read_text())
KEY = "d_all"
RUNS = defaultdict(list)
for k, v in N["runs"].items():
    RUNS[re.sub(r"^loop_|_s\d+$", "", k)].append(v)
GRAY = "#7a7a7a"


def per_seed(prefix: str, th: float, key: str = KEY) -> tuple[np.ndarray, np.ndarray]:
    rs = RUNS[prefix]
    assert len(rs) == 3, prefix
    return (np.array([100 * r[f"novel_{th}_{key}"] / r["sims"] for r in rs]),
            np.array([r[f"gain_from_start_{th}_{key}"] for r in rs]))


def arm(prefix: str, th: float, key: str = KEY) -> tuple[float, float]:
    y, g = per_seed(prefix, th, key)
    return y.mean(), g.mean()


def ledger(path):
    return [r for r in map(json.loads, open(path)) if r.get("fidelity") == "high_fidelity"]


def trade() -> dict:
    return json.loads((ROOT / "results/generators/trade_study.json").read_text())


def repair_rates() -> dict[str, tuple[int, int]]:
    method = {d["id"]: d["method"] for d in map(json.loads, open(ROOT / "data/gen/repair_designs.jsonl"))}
    out = defaultdict(lambda: [0, 0])
    for r in ledger(ROOT / "data/gen/runs/repair.jsonl"):
        m = method[r["id"]]; out[m][1] += 1; out[m][0] += int(r["ok"] and r["max_violation"] <= 0.01)
    return dict(out)


SCREEN_ML = "Boosted trees predict crash, pass and " + LGB + ";\nsimulate the 60 with the best expected front gain"


def track_b_rows() -> list[dict]:
    rows = []
    for title, prefix, th, budget, poster in (("ML screen: ordinary blends", "b60", 0.003, "293–300", True),
                                              ("ML screen: wider blends", "w60", 0.003, "480", False),
                                              ("ML screen: strict novelty (≥ 0.01)", "s60", 0.01, "300", True)):
        (ys, gs), (yr, gr) = arm(f"{prefix}_screen", th), arm(f"{prefix}_random", th)
        row = dict(track="B", poster=poster, method=title, ml=SCREEN_ML, vs=f"Random picks (no ML)\n3 seeds × {budget} sims each",
                   result=f"{ys:.0f} vs {yr:.0f} new per 100 sims\nfront +{gs:.2f} vs +{gr:.2f}",
                   lift=[ys / yr], glift=[gs / gr], color=SCREEN, verdict="More designs,\nsame front")
        if prefix == "s60":
            y4s, y4r = arm("s60_screen", th, "d4")[0], arm("s60_random", th, "d4")[0]
            pair = per_seed("s60_screen", th)[0] / per_seed("s60_random", th)[0]
            row["note"] = (f"×{y4s / y4r:.1f} with the 4×4-only novelty the runs selected on; "
                           f"×{pair.min():.1f}–{pair.max():.1f} across seeds")
            row["verdict"] = "More designs; front\n≤ distance rule"
        rows.append(row)
    (yn, gn), (yr, gr), (ys, gs) = arm("s60_nearest", 0.01), arm("s60_random", 0.01), arm("s60_screen", 0.01)
    y4n, y4s = arm("s60_nearest", 0.01, "d4")[0], arm("s60_screen", 0.01, "d4")[0]
    rows.append(dict(track="B", poster=True, method="Reference: nearest-first (no ML)",
                     ml="Simulate the candidates closest to the\npublic designs first; no model",
                     vs="Random picks (no ML)\n3 seeds × 300 sims each",
                     result=f"{yn:.0f} vs {yr:.0f} new per 100 sims\nfront +{gn:.2f} vs +{gr:.2f}",
                     lift=[yn / yr], glift=[gn / gr], color=CONTROL, verdict="Distance alone:\nmost of the lift",
                     note=f"screen vs this rule: ×{ys / yn:.2f} designs (×{y4s / y4n:.2f} with 4×4 novelty), ×{gs / gn:.2f} front"))
    yb, gb = arm("b60_screen", 0.003)
    yw, gw = (np.mean([100 * {c[0]: c for c in r["curve_0.003_d_all"]}[300][1] / 300 for r in RUNS["w60_screen"]]),
              np.mean([{c[0]: c for c in r["curve_0.003_d_all"]}[300][2] for r in RUNS["w60_screen"]]))
    gens = [("V", "g60_vae_z32_b0.1"), ("G", "g60_gmm_k16_n16"), ("D", "g60_diff_w256_s3k_t0.5")]
    vals = [arm(p, 0.003) for _, p in gens]
    rows.append(dict(track="B", poster=True, method="Generators propose designs",
                     ml="VAE (V), Gaussian mixture (G), diffusion (D)\nsample new shapes; the screen then picks",
                     vs="Screened ordinary blends\n3 seeds × 300 sims each",
                     result=", ".join(f"{v[0]:.0f}" for v in vals) + f" vs {yb:.0f} new per 100 sims\n"
                            + "front " + ", ".join(f"+{v[1]:.2f}" for v in vals) + f" vs +{gb:.2f}",
                     lift=[v[0] / yb for v in vals], glift=[v[1] / gb for v in vals], marks=[g for g, _ in gens],
                     color=TRACK_B, verdict="Hurt: no\nfront gain",
                     note=f"vs screened wider blends, same seeds, first 300 sims: {yw:.0f} per 100 sims, front +{gw:.2f}"))
    pil = trade()["pilot"]
    names = ["cvae_z8_b0.1", "cdiff_w256_s3k", "diff_w256_s3k_edit0.1", "vae_z32_b0.1_t0.3"]
    p, n = sum(pil[k]["passed"] for k in names), sum(pil[k]["simulated"] for k in names)
    pr = [pil[k]["predicted_pass_rate"] for k in names]
    bl = N["runs"]["loop_pilotw_l3w2"]
    rows.append(dict(track="B", poster=True, method="Targeted and near-data generators",
                     ml="cVAE and conditional diffusion aimed at (A, " + LGB + ");\ndiffusion edits, low-temperature VAE",
                     vs="Random blends (no ML)\none unscreened 60-sim pilot",
                     result=f"{p} of {n} pass vs {bl['passed']} of {bl['sims']}\n(the screen predicted {min(pr):.0%}–{max(pr):.0%})",
                     lift=[(p / n) / (bl["passed"] / bl["sims"])], glift=[], color=TRACK_B, weak=True, verdict="Failed"))
    rr = repair_rates(); loc = rr["repair:local"]
    rows.append(dict(track="B", method="Repair generated designs",
                     ml="Replace each VAE / diffusion design with\nthe closest blend of nearby public designs",
                     vs="Random local blends (no ML)\nsame repair, 30 sims each",
                     result=f"{rr['repair:vae'][0]}/{rr['repair:vae'][1]} and {rr['repair:diff'][0]}/{rr['repair:diff'][1]} pass"
                            f" vs {loc[0]}/{loc[1]}",
                     lift=[(rr[k][0] / rr[k][1]) / (loc[0] / loc[1]) for k in ("repair:vae", "repair:diff")], glift=[],
                     color=TRACK_B, weak=True, verdict="No gain"))
    sc = json.loads((ROOT / "results/seeded/screen_compare.json").read_text())["models"]
    ab = [m["blends"]["wide blend arms"]["auc"] for m in sc.values()]
    ag = [m["gen_unseen"]["generator loop arms"]["auc"] for m in sc.values()]
    ap = [m["gen_unseen"]["generator pilot"]["auc"] for m in sc.values()]
    rows.append(dict(track="B", method="Which screen model",
                     ml="Boosted trees (± distance), forest, neural\nnet, nearest neighbours, GP classifier",
                     vs="Each other\non held-out simulations",
                     result=f"AUC {min(ab):.2f}–{max(ab):.2f} on held-out blends\n{min(ag):.2f}–{max(ag):.2f} on screen-picked generated",
                     lift=[], glift=[], color=TRACK_B, verdict="Choice barely\nmatters",
                     note=f"{min(ap):.2f}–{max(ap):.2f} on the unscreened generator pilot"))
    return rows


# Track A (Leif's tests). Lift = comparator / method where lower is better (errors, gaps, runs).
TRACK_A_ROWS = [
    dict(method="Reference: non-ML finisher (Tests 8–9)", poster=True, color=GRAY,
         ml="Retuned ALM-NGOpt + high-fidelity offset\ncorrection; not ML",
         vs="Paper's ALM-NGOpt settings\n(Test 7), same start",
         result="best gap 0.078 → 0.033 → first feasible\n(0.0087); made every Track A design",
         lift=[], glift=[], verdict="Does all\nthe passing"),
    # polish.json / alm_warmstart.json (0.0778 -> 0.0776 with the paper's settings); multifid.json
    dict(method="Neural-net surrogate (Test 1)",
         ml="Predicts the 7 metrics from the shape,\nto screen or search without simulating",
         vs="Boosted trees (also ML)\nsame held-out split (13.6k)",
         result="QI error 0.12 vs 0.21 (131 designs,\nlog10 QI < −3); R² 0.92–1.00 for both",
         lift=[0.208 / 0.119], glift=[], verdict="Lower QI error\nnear the limit"),
    # surrogate.json: */qi_in_the_region_we_need.true_log10_qi_below_-3.0.mae; */per_metric/*/r2
    dict(method="Optimize on the surrogate (Tests 2, 2b)", poster=True,
         ml="Search the surrogate's predictions;\nsimulate only the final design",
         vs="Physics in the loop (no ML)\n1,600 cheap sims; not matched",
         result="6 of 80 solve (small steps 6 of 40), best 0.43\nvs 17 of 20, best 0.13; none feasible",
         lift=[], glift=[], verdict="Failed:\nsurrogate fooled"),
    # search.json small/large.vmec_failed, best_candidate_worst; search_pca.json; loop.json control
    dict(method="VAE latent space (Test 3)",
         ml="Compress each shape to 16 numbers;\nsample and search there",
         vs="PCA (linear)\nsame 16 numbers",
         result="84% vs 26% of samples solve (×1.5–3.2\nover sizes 4–32); none near feasible",
         lift=[42 / 13], glift=[], verdict="Valid shapes,\nnot better ones"),
    # compression.json B_sampling.vae*/pca*.vmec_solved; A_reconstruction.*.mae_log10_qi
    dict(method="Surrogate-picked VAE steps (Test 5)",
         ml="Surrogate scores 4,000 latent steps;\nsimulate the best 8 each round",
         vs="Random PCA steps (no ML)\n1,600 cheap sims each, 20 seeds",
         result="median gap 0.17 vs 0.23 (cheap sims)\nbest 0.096 vs 0.132 (high fidelity)",
         lift=[0.2333 / 0.1735], glift=[], verdict="Unclear: steps\n3.7× larger"),
    # loop.json vae/control median best worst at very low fidelity; best_final_worst_hi; step sizes 0.694 vs 0.188
    dict(method="Surrogate-picked PCA steps (Test 5)", poster=True,
         ml="The same surrogate scoring random PCA\nsteps of the same size",
         vs="Random PCA steps (no ML)\n1,600 cheap sims each, 20 seeds",
         result="median gap 0.24 vs 0.23 (cheap sims)\nsame step size",
         lift=[0.2333 / 0.2420], glift=[], verdict="No gain"),
    # loop.json surrogate/control
    dict(method="Conditional VAE starts (Test 12)", poster=True, weak=True,
         ml="Generate starts at each A limit; the\nnon-ML finisher takes over",
         vs="Closest known design\nas the start (Test 11)",
         result="each reached 1 of 5 limits (A ≈ 11.6): 21 vs 42\nhigh-fidelity runs; " + LGB + " 9.30 vs 8.64",
         lift=[42 / 21], glift=[10.80 / 4.85], verdict="Mixed (n = 1)",
         note="the cVAE starts were 4–8× farther from feasible at every limit"),
    # ladder/gen test vs chain.json; Test 10 + cVAE arm HV 87.33 vs Test 10 + chain 81.38 (from 76.53)
    dict(method="Diffusion-edit starts (Test 15)", poster=True, weak=True,
         ml="Noise and denoise our feasible designs,\nthen refine them on the surrogate",
         vs="Ladder from existing designs\n(Test 14, run earlier)",
         result="same 3 targets, same tolerance: 2 reached in 5\niterations vs 0 of 3 in 90",
         lift=[], glift=[], verdict="Helped at 2\ntargets (n = 2)",
         note="ran after Test 14, trained on its results; the in-test no-ML start had the best median gap"),
    # diffusion.json targets reached and iterations; compact.json (Test 14) 0 of 3 at 30 iterations each
    dict(method="Surrogate gradient refinement (15, 17)",
         ml="Push generated designs toward the targets\nalong the surrogate's gradient",
         vs="Unrefined samples from\nthe same diffusion model",
         result="median gap 0.30 vs 0.215 (Test 15)\n0.29 vs 0.14 (Test 17)",
         lift=[0.215 / 0.300, 0.144 / 0.287], glift=[], verdict="Hurt in Test 17,\nmixed in 15"),
    # diffusion.json / diffusion2.json median gap of screened candidates, refined vs diff_raw
    dict(method="Generators retrained on our data (17)", poster=True,
         ml="Diffusion + cVAE retrained on 56k of our\nsimulations, aimed at A 9–10",
         vs="Non-ML descent, same run\n(after the generators)",
         result="generators 0 of 5 targets; descent 0 of 2\n(14 near-copies at A 10.2, front +0.36)",
         lift=[], glift=[], verdict="Failed (both\nstalled at A 10.2)",
         note="surrogate ranking of the raw samples: Spearman −0.05 (n = 60)"),
    # diffusion2.json n_feasible_new = 0; descent2.json n_feasible_descent2 = 14, HV 138.596 -> 138.955
]


def draw(rows: list[dict], name: str) -> None:
    lo, hi = 0.04, 12.0
    row_h, head = 0.8, 0.6
    W = 13.7
    groups = [("B", "Track B: from the public designs"), ("A", "Track A: from the dataset")]
    nrows = len(rows) + sum(1 for g, _ in groups if any(r["track"] == g for r in rows))
    H = head + nrows * row_h + 1.0
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cols = dict(method=0.1, vs=3.35, result=5.5, lift=8.25, verdict=11.95)
    lift_w = 2.3
    for k, lab in (("method", "Method"), ("vs", "Compared with"), ("result", "Result"), ("verdict", "Verdict")):
        ax.text(cols[k], head - 0.15, lab, fontsize=11, fontweight="bold", color=INK2, va="bottom")
    ax.text(cols["lift"] + lift_w / 2, head - 0.15, "Lift vs the comparator (log scale)", fontsize=11,
            fontweight="bold", color=INK2, va="bottom", ha="center")
    ax.plot([0.1, W - 0.05], [head, head], color=INK, lw=0.9)

    def lx(v):
        v = np.clip(v, lo, hi)
        return cols["lift"] + lift_w * (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))

    def ticks(y):
        for v, lab in ((0.1, "0.1×"), (1, "1×"), (10, "10×")):
            ax.text(lx(v), y, lab, fontsize=9, color=INK2, ha="center", va="top")

    y = head
    for g, gtitle in groups:
        grp = [r for r in rows if r["track"] == g]
        if not grp:
            continue
        ax.text(0.1, y + row_h * 0.6, gtitle, fontsize=12, fontweight="bold",
                color=TRACK_B if g == "B" else TRACK_A, va="center")
        y += row_h
        y_top = y
        for i, r in enumerate(grp):
            yc = y + row_h * 0.45
            if i % 2 == 0:
                ax.add_patch(plt.Rectangle((0.05, y), W - 0.1, row_h, color="#f5f5f5", zorder=0, lw=0))
            ax.text(cols["method"], yc - 0.17, r["method"], fontsize=10.5, fontweight="bold", va="center")
            ax.text(cols["method"], yc + 0.15, r["ml"], fontsize=8.8, color=INK3, va="center", linespacing=1.1)
            ax.text(cols["vs"], yc, r["vs"], fontsize=9.2, color=INK2, va="center", linespacing=1.2)
            ax.text(cols["result"], yc, r["result"], fontsize=9.4, color=INK, va="center", linespacing=1.25)
            weak = r.get("weak", False)
            for j, v in enumerate(r["lift"]):
                ax.plot(lx(v), yc - 0.1, "o", ms=8, mfc="white" if weak else r["color"], mec=r["color"],
                        mew=1.6 if weak else 0, zorder=4)
                if v < lo:
                    ax.text(lx(v) - 0.08, yc - 0.1, "0", fontsize=8.5, color=INK2, ha="right", va="center")
                if r.get("marks"):
                    ax.text(lx(v), yc - 0.27, r["marks"][j], fontsize=8, color=INK2, ha="center", va="center")
            for j, v in enumerate(r["glift"]):
                ax.plot(lx(v), yc + 0.17, "D", ms=6.5, mfc="white", mec=r["color"], mew=1.6, zorder=4)
                if v < lo:
                    ax.text(lx(v) - 0.08, yc + 0.17, "0", fontsize=8.5, color=INK2, ha="right", va="center")
            if r["lift"]:
                ax.text(cols["lift"] + lift_w + 0.1, yc - 0.1, "×" + " / ".join(f"{v:.1f}" for v in r["lift"]),
                        fontsize=8.8, color=INK2, va="center")
            if r["glift"]:
                ax.text(cols["lift"] + lift_w + 0.1, yc + 0.17, "×" + " / ".join(f"{v:.1f}" for v in r["glift"]),
                        fontsize=8.8, color=INK2, va="center")
            if not r["lift"] and not r["glift"]:
                ax.text(lx(1.0) + 0.1, yc, "no ratio", fontsize=8.5, color=INK3, va="center", style="italic")
            ax.text(cols["verdict"], yc, r["verdict"], fontsize=10, fontweight="bold", va="center", linespacing=1.1)
            if r.get("note"):
                ax.text(cols["vs"], y + row_h - 0.04, r["note"], fontsize=8.5, color=INK3, va="bottom")
            y += row_h
        x1 = lx(1.0)
        for k in range(len(grp)):           # gridlines per row, stopping above the note line
            y0 = y_top + k * row_h
            ax.plot([x1, x1], [y0 + 0.04, y0 + row_h - 0.2], color=INK2, lw=0.9, zorder=2)
            for v in (0.1, 10):
                ax.plot([lx(v)] * 2, [y0 + 0.04, y0 + row_h - 0.2], color="#dddddd", lw=0.7, zorder=1)
        ticks(y + 0.06)
        y += 0.3
    ax.text(lx(0.25), y + 0.0, "← worse than the comparator", fontsize=9, color=INK3, ha="center", va="top")
    ax.text(lx(4.0), y + 0.0, "better →", fontsize=9, color=INK3, ha="center", va="top")
    ax.plot([], [])
    key = ("●  the row's measure (Track B: new passing designs per 100 simulations)     ◇  front gain (hypervolume added)     "
           "hollow  =  one to three trials, not seeded repeats")
    ax.text(0.1, y + 0.35, key, fontsize=9, color=INK2, va="top")
    ax.text(0.1, y + 0.62, f"Track A: no generated or surrogate-proposed design passed directly; all {N['track_a']['designs']:,} came from the "
            "non-ML finisher or from stretching its designs. Directly, 24 came from generated starts; by ancestry, most descend from ML-proposed starts.",
            fontsize=9, color=INK2, va="top")
    save(fig, name)


def markdown(rows: list[dict]) -> None:
    lines = ["| Track | Method | What it does | Compared with | Result | Lift: row's measure (>1 favours the method) | Lift: front gain | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda xs: " / ".join(f"×{v:.2f}" for v in xs) if xs else "—"  # noqa: E731
        clean = lambda s: s.replace("\n", " ").replace(LGB, "L∇B")  # noqa: E731
        lines.append(f"| {r['track']} | {clean(r['method'])} | {clean(r['ml'])} | {clean(r['vs'])} | {clean(r['result'])}"
                     + (f" ({clean(r['note'])})" if r.get("note") else "") + f" | {f(r['lift'])} | {f(r['glift'])} | "
                     f"{clean(r['verdict'])} |")
    (OUT / "ml_methods_table.md").write_text("\n".join(lines) + "\n")
    print("wrote results/poster/ml_methods_table.md")


if __name__ == "__main__":
    rows = track_b_rows() + [dict(r, track="A", color=r.get("color", TRACK_A)) for r in TRACK_A_ROWS]
    draw(rows, "ml_methods_table")
    draw([r for r in rows if r.get("poster")], "ml_methods_table_poster")
    markdown(rows)
