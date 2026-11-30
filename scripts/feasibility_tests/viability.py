"""Viability pipeline: which of Track A's designs hold up beyond the benchmark's own checks?

The pool is the strict front: designs that pass all five Benchmark 3 constraints with zero
violation (no use of the 1% tolerance) and have the best L_gradB among strict designs at their
aspect ratio. Each stage below is its own resumable script; this file picks the pool and
collects every stage's ledger into one scorecard.

    1. beta_check.py        VMEC++ at <beta> = 0-5%, p ~ 1 - s, zero current: benchmark
                            constraints, magnetic well and Mercier at each beta
    2. resolution_check.py  199 surfaces, 14x14 modes, 2x QI sampling (plus a convergence ladder)
    3. desc_physics.py      independent DESC solves at beta 0 and 2%: effective ripple, Gamma_c,
                            Mercier and ideal ballooning
    4. coil_check.py        SIMSOPT filament coils at fixed complexity, in units of a

Choices follow published practice for QI designs (beta scans to 5%: W7-X, Stellaris,
Infinity Two, ConStellaration v2; evaluation at beta = 2%: Goodman et al. 2024; coil error
<= 3e-3: Gil et al. 2025). See results/feasibility_tests/viability.json for the scorecard.

    python scripts/feasibility_tests/viability.py --ids      # print the pool's ids
    python scripts/feasibility_tests/viability.py --report   # build the scorecard
    python scripts/feasibility_tests/viability.py --figures  # scorecard figures, CSV and shortlist

Reads only our own Track A ledgers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import resolution_check as rc  # noqa: E402

DESIGN_BETA = 0.02


def strict(r: dict | None) -> bool:
    """Every constraint met with no violation at all. The benchmark's 1% tolerance is a scoring
    rule for the leaderboard; this pipeline asks whether the constraints actually hold."""
    return bool(r) and r["worst"] == 0


def pool() -> list[dict]:
    """The strict front: worst violation 0, best L_gradB at each aspect ratio."""
    out, best = [], -np.inf
    for d in rc.designs():  # sorted by AR, then L_gradB descending
        if d["worst"] == 0 and d["L_gradB"] > best:
            out.append(d)
            best = d["L_gradB"]
    return out


def holds(beta: float) -> list[dict]:
    """Pool designs that pass strictly at every scanned beta up to `beta` (stage 1 result)."""
    rows = {r["id"]: r for r in json.loads((rc.RESULTS / "viability.json").read_text())}
    return [d for d in pool() if (rows.get(d["id"], {}).get("beta_limit") or 0) >= beta - 1e-9]


def _latest(path: Path, key) -> dict:
    out = {}
    for r in rc.read(path):
        if r.get("ok"):
            out[key(r)] = r
    return out


def report() -> None:
    ds = pool()
    beta = _latest(rc.DATA / "beta_ledger.jsonl", lambda r: (r["id"], round(r["beta_target"], 3)))
    res = _latest(rc.LEDGER, lambda r: (r["id"], r["variant"]))
    desc = _latest(rc.DATA / "desc_physics_ledger.jsonl", lambda r: (r["id"], r["beta_target"]))
    descv = _latest(rc.DATA / "desc_ledger.jsonl", lambda r: (r["id"], r["M"]))
    coils = {}
    for r in rc.read(rc.DATA / "coil_ledger.jsonl"):
        if r.get("ok") and r.get("protocol") == "v2":
            k = (r["id"], r["d"])
            if k not in coils or r["bn_mean"] < coils[k]["bn_mean"]:
                coils[k] = r
    rows = []
    for d in ds:
        i = d["id"]
        b = {bt: beta.get((i, bt)) for bt in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)}
        held = [bt for bt, r in b.items() if strict(r)]
        limit = 0.0
        for bt in sorted(b):  # highest beta reached with every lower beta also passing
            if strict(b[bt]):
                limit = bt
            else:
                break
        r_all = res.get((i, "all"))
        d0, d2 = desc.get((i, 0.0)), desc.get((i, DESIGN_BETA))
        row = dict(
            id=i, aspect_ratio=d["aspect_ratio"], L_gradB=d["L_gradB"], source=d["source"],
            beta_limit=limit if b[0.0] else None, beta_passed=held,
            beta_worst={f"{bt:.2f}": r["worst"] for bt, r in b.items() if r},
            mercier_unstable_fraction={f"{bt:.2f}": r["mercier_unstable_fraction"] for bt, r in b.items() if r},
            hires_pass=strict(r_all) if r_all else None,
            hires_worst=r_all["worst"] if r_all else None,
            hires_violated={c: v for c, v in r_all["violations"].items() if v > 0} if r_all else None,
            desc_pass=strict(descv[(i, 10)]) if (i, 10) in descv else None,
            desc_worst=descv[(i, 10)]["worst"] if (i, 10) in descv else None,
            eps_eff=d0.get("eps_eff") if d0 else None, gamma_c=d0.get("gamma_c") if d0 else None,
            eps_eff_beta2=d2.get("eps_eff") if d2 else None,
            ballooning_max_lambda_beta2=d2.get("ballooning_max_lambda") if d2 else None,
            ballooning_stable_beta2=d2.get("ballooning_stable") if d2 else None,
            desc_mercier_unstable_fraction_beta2=d2.get("mercier_unstable_fraction") if d2 else None,
            coils={f"{k[1]:g}": dict(bn_mean=v["bn_mean"], bn_max=v["bn_max"], valid=v["valid"],
                                      ncoils=v["ncoils"]) for k, v in coils.items() if k[0] == i},
        )
        rows.append(row)
    rc.RESULTS.mkdir(parents=True, exist_ok=True)
    (rc.RESULTS / "viability.json").write_text(json.dumps(rows, indent=1))
    n = len(rows)
    def count(f):
        return sum(1 for r in rows if f(r))
    print(f"pool {n}; beta scan done {count(lambda r: r['beta_limit'] is not None)}; "
          f"holds 1% {count(lambda r: (r['beta_limit'] or 0) >= 0.01)}; "
          f"holds 2% {count(lambda r: (r['beta_limit'] or 0) >= 0.02)}; "
          f"hi-res pass {count(lambda r: r['hires_pass'])}/{count(lambda r: r['hires_pass'] is not None)}; "
          f"DESC pass {count(lambda r: r['desc_pass'])}/{count(lambda r: r['desc_pass'] is not None)}")


RHO_STAB = np.linspace(0.15, 0.95, 9)  # desc_physics.py's Mercier and ballooning surfaces
SHORTLIST = {  # one design per role, all passing every stage strictly, with coils and Poincare checked
    "5a09ab9d5d": "most compact",
    "a6fd34d71c": "holds beta 3% at AR 15",
    "83a1dd68e0": "AR 16, 6 coils",
    "f8c0ea7c57": "lowest coil field error",
}


def passes_all(r: dict) -> bool:
    return (r["beta_limit"] or 0) >= DESIGN_BETA - 1e-9 and bool(r["hires_pass"]) and bool(r["desc_pass"])


def best_coil(r: dict) -> dict | None:
    c = [v for v in r["coils"].values() if v["valid"]]
    return min(c, key=lambda v: v["bn_mean"]) if c else None


def balloon_onset(r: dict) -> float | None:
    lam = r["ballooning_max_lambda_beta2"]
    if lam is None:
        return None
    bad = [rho for rho, x in zip(RHO_STAB, lam) if x > 0]
    return float(bad[0]) if bad else 1.0


def figures() -> None:
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((rc.RESULTS / "viability.json").read_text())
    poinc = {r["id"]: r for r in rc.read(rc.DATA / "poincare_ledger.jsonl")}

    # flat scorecard, one row per pool design
    with (rc.RESULTS / "viability_scorecard.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "aspect_ratio", "L_gradB", "beta_limit", "hires_pass", "desc_pass", "passes_all",
                    "eps_eff_r075_beta0", "eps_eff_r075_beta2", "ballooning_onset_rho_beta2",
                    "mercier_unstable_fraction_beta2", "coils_per_half_period", "coil_bn_mean",
                    "poincare_lines_kept_inside"])
        for r in rows:
            c, pc = best_coil(r), poinc.get(r["id"])
            kept = (sum(1 for z, lost in zip(pc["start_Z"], pc["lost"]) if z <= pc["boundary_Z"] and not lost),
                    sum(1 for z in pc["start_Z"] if z <= pc["boundary_Z"])) if pc else None
            w.writerow([r["id"], round(r["aspect_ratio"], 3), round(r["L_gradB"], 3), r["beta_limit"],
                        r["hires_pass"], r["desc_pass"], passes_all(r),
                        r["eps_eff"][2] if r["eps_eff"] else "", r["eps_eff_beta2"][2] if r["eps_eff_beta2"] else "",
                        balloon_onset(r) if balloon_onset(r) is not None else "",
                        r["desc_mercier_unstable_fraction_beta2"] if r["desc_mercier_unstable_fraction_beta2"] is not None else "",
                        c["ncoils"] if c else "", c["bn_mean"] if c else "",
                        f"{kept[0]}/{kept[1]}" if kept else ""])

    # one marker per outcome (shape and colour both differ, so colour is never the only cue)
    groups = [
        ("passes every stage strictly", lambda r: passes_all(r), dict(marker="o", color="#2a78d6")),
        ("holds beta 2%, misses hi-res or DESC", lambda r: (r["beta_limit"] or 0) >= DESIGN_BETA - 1e-9
         and not passes_all(r), dict(marker="^", color="#eb6834")),
        ("does not hold beta 2%", lambda r: (r["beta_limit"] or 0) < DESIGN_BETA - 1e-9,
         dict(marker="x", color="#8a8984")),
    ]
    ink, muted = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
    rng = np.random.default_rng(0)

    def scatter(ax, y, jitter=0.0):
        for label, keep, style in groups:
            pts = [(r["aspect_ratio"], y(r)) for r in rows if keep(r) and y(r) is not None]
            if not pts:
                continue
            x, v = np.array(pts).T
            v = v + jitter * rng.uniform(-1, 1, len(v))
            ax.scatter(x, v, s=34 if style["marker"] == "^" else 24, linewidths=0.8 if style["marker"] != "x" else 1.2, label=label,
                       **(style if style["marker"] == "x" else dict(style, edgecolors="#fcfcfb")))
        for i, role in SHORTLIST.items():
            r = next(r for r in rows if r["id"] == i)
            if y(r) is not None:
                ax.scatter(r["aspect_ratio"], y(r), s=110, facecolors="none", edgecolors=ink, linewidths=1.0)
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.set_axisbelow(True)

    ax = axs[0, 0]
    scatter(ax, lambda r: None if r["beta_limit"] is None else 100 * r["beta_limit"], jitter=0.12)
    ax.set_ylabel("highest beta held, %")
    ax.set_title("a. Beta limit (VMEC++, every constraint, zero violation)", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)

    ax = axs[0, 1]
    scatter(ax, lambda r: 1e3 * best_coil(r)["bn_mean"] if best_coil(r) else None)
    for n, (x, y) in {4: (10.6, 2.75), 5: (13.6, 2.35), 6: (16.6, 1.95), 7: (18.6, 1.45)}.items():
        ax.text(x, y, f"{n} coils", color=muted, fontsize=7.5)
    ax.axhline(3, color=muted, lw=0.8, ls="--")
    ax.text(20.1, 3.0, "3e-3 limit", color=muted, fontsize=7.5, va="bottom", ha="right")
    ax.set_ylabel("coil field error <|B.n|>/<|B|>, x1e-3")
    ax.set_ylim(0, 3.4)
    ax.set_title("b. Best SIMSOPT coil set (coils per half period labelled)", loc="left", fontsize=9)

    ax = axs[1, 0]
    scatter(ax, lambda r: 100 * r["eps_eff_beta2"][2] if r["eps_eff_beta2"] else None)
    ax.axhline(1, color=muted, lw=0.8, ls="--")
    ax.text(9.3, 1.0, "about 1%: acceptable", color=muted, fontsize=7.5, va="bottom")
    ax.set_ylim(0, None)
    ax.set_ylabel("effective ripple at rho = 0.75, %")
    ax.set_xlabel("aspect ratio")
    ax.set_title("c. Effective ripple at beta = 2% (DESC)", loc="left", fontsize=9)

    ax = axs[1, 1]
    scatter(ax, balloon_onset, jitter=0.012)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("innermost ballooning-unstable rho")
    ax.set_xlabel("aspect ratio")
    ax.set_title("d. Ideal ballooning at beta = 2% (DESC; unstable outside)", loc="left", fontsize=9)

    fig.text(0.01, 0.005, "Ringed: the shortlist. Strict pass = zero violation (no 1% tolerance). "
             "Pressure p ~ 1 - s, zero current.", fontsize=7.5, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(rc.RESULTS / "viability_scorecard.png", dpi=180)
    plt.close(fig)

    # Poincare panels of the shortlist, stacked
    imgs = [(i, rc.RESULTS / f"poincare_{i}.png") for i in SHORTLIST if (rc.RESULTS / f"poincare_{i}.png").exists()]
    fig, axs = plt.subplots(len(imgs), 1, figsize=(10, 3.75 * len(imgs)))
    for ax, (i, path) in zip(np.atleast_1d(axs), imgs):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(rc.RESULTS / "viability_poincare.png", dpi=150)
    plt.close(fig)

    print(f"{sum(passes_all(r) for r in rows)} of {len(rows)} pass every stage strictly")
    print("shortlist:")
    for i, role in SHORTLIST.items():
        r = next(r for r in rows if r["id"] == i)
        c, pc = best_coil(r), poinc.get(i)
        print(f"  {i} AR {r['aspect_ratio']:.1f}  L_gradB {r['L_gradB']:.2f}  beta {100 * r['beta_limit']:.0f}%  "
              f"coils {c['ncoils']} at {c['bn_mean']:.1e}  eps_eff(0.75, 2%) {100 * r['eps_eff_beta2'][2]:.1f}%  "
              f"balloon from rho {balloon_onset(r):.2f}  Poincare {'done' if pc else 'missing'}  ({role})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ids", action="store_true")
    p.add_argument("--min-beta", type=float, default=None,
                   help="with --ids: only designs that hold this beta in stage 1")
    p.add_argument("--report", action="store_true")
    p.add_argument("--figures", action="store_true")
    a = p.parse_args()
    if a.ids:
        print(",".join(d["id"] for d in (pool() if a.min_beta is None else holds(a.min_beta))))
    if a.report:
        report()
    if a.figures:
        figures()


if __name__ == "__main__":
    main()
