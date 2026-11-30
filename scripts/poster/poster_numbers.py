"""Every number the poster and report figures show, computed once from the ledgers.

Reads (never writes) the seeded track's training table data/seeded/train.npz (rebuilt from the
ledgers by loop.py every round, or by scripts/seeded/training_data.py), the ledgers, the public
designs at every resolution, the paper baseline's re-scored designs and Track A's designs as
snapshotted by track_a_snapshot.py (results/poster/track_a_designs.json). Writes
results/poster/numbers.json and results/poster/track_b_novel_passes.csv.

Definitions:
  pass        high-fidelity, did not crash, max normalized violation <= 0.01
  novelty     RMS surface distance to the nearest public design, in units of major radius
                d4    against public NFP-3 designs stored at 4x4 (families.nearest_public;
                      what every recorded run selected on)
                d_all against public NFP-3 designs at every resolution (fullres.standard,
                      zero-padded). Stricter: 2% of our passes fail it at 0.003 (93 of 4,921),
                      but 30% at 0.01 (474 of 1,590), because higher-resolution public designs
                      whose extra terms are tiny sit near our strict-novelty designs.
              Distances within 1e-9 of a threshold count as on it (float ties).
  novel       d >= 0.003; strict: d >= 0.01. Headline numbers use d_all. Novelty is measured
              against public designs only: replicate runs make near-copies of each other, so
              'distinct' counts designs also >= 0.003 from each other (greedy, in order of A).
  front gain  (arm comparisons; gain_from_start_*) hypervolume (reference A 20, L_gradB -1) a
              run's own novel passes add to the front every arm started from: the public NFP-3
              4x4 designs plus the shared surface-batch passes (59 at d_all >= 0.003, 15 at
              >= 0.01; surface.py's no-ML batch of blends and small steps, simulated before
              any loop ran). This
              reproduces results/seeded/arm_comparison.json exactly under d4. gain_* (from the
              public front alone) is stored too but not plotted; measured that way random picks
              add more than the screen in every group.
  scope       Track B's front is the NFP-3 4x4 design space (public HV 205.518). For context,
              also stored: the public NFP-3 front at every resolution and the full public front
              (NFP 3-5), each with and without our designs.
  simulations every high-fidelity simulation of the 4x4 search: data/seeded/runs plus the
              generator pilot and repair runs in data/gen, whose designs are not in the training
              table, so the pass counts exclude them (39 + 70 novel passes, within the 4x4 front).
              Not counted: refining the leaders' designs (data/refine), the runs on Track A's
              designs (data/track_a) and the full-resolution pilot (data/fullres).

    python scripts/poster/poster_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "seeded"), str(ROOT / "scripts")]
import fullres  # noqa: E402
from families import NOVELTY, STRICT, load as load_public, nearest_public  # noqa: E402
from loop import REF_A, REF_L, hypervolume  # noqa: E402
from screen import TOL, load_table  # noqa: E402
from shapes import from_vector  # noqa: E402

OUT = ROOT / "results" / "poster"
RUNS = ROOT / "data" / "seeded" / "runs"
GEN_PILOT = ROOT / "data" / "gen" / "runs" / "pilot.jsonl"


def ledger_rows(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.open()) if r.get("fidelity") == "high_fidelity"]


def run_of_id() -> dict[str, str]:
    """Which ledger (run) simulated each design id."""
    out = {}
    for f in sorted(RUNS.glob("*.jsonl")) + [GEN_PILOT]:
        name = "gen_pilot" if f == GEN_PILOT else f.stem
        for r in ledger_rows(f):
            out.setdefault(r["id"], name)
    return out


def all_res_distance(X: np.ndarray) -> np.ndarray:
    """Distance from 4x4 standard-form vectors to the nearest public NFP-3 design of any resolution."""
    pub = fullres.load_public()
    nn = NearestNeighbors(n_neighbors=1).fit(pub["X"][pub["nfp"] == 3])
    V = np.array([fullres.vec(*fullres.standard(from_vector(x))[:2]) for x in X])
    d, _ = nn.kneighbors(V)
    # the same distance restricted to 4x4-stored public designs must reproduce families.nearest_public
    four = (pub["nfp"] == 3) & np.array([s == (5, 9) for s in pub["shape"]])
    d4_check, _ = NearestNeighbors(n_neighbors=1).fit(pub["X"][four]).kneighbors(V)
    return d[:, 0], d4_check[:, 0], pub


def front_points(A: np.ndarray, L: np.ndarray) -> list[list[float]]:
    """Non-dominated (A, L) points, sorted by A (minimize A, maximize L)."""
    o = np.lexsort((-L, A)); best, pts = -np.inf, []
    for i in o:
        if L[i] > best:
            pts.append([float(A[i]), float(L[i])]); best = L[i]
    return pts


EPS = 1e-9          # distances this close to a threshold count as on it


def snap(d: np.ndarray) -> np.ndarray:
    d = d.copy()
    for th in (NOVELTY, STRICT):
        d[np.abs(d - th) < EPS] = th
    return d


def group_of(run: str) -> str:
    """Which kind of method produced a design: the no-ML surface batch, an ML-screened loop
    (screened blends or generators), or an unscreened loop (random picks, nearest-first)."""
    if run in ("surface", "surface_retry", "pilot"):
        return "no-ML surface batch"
    if run.startswith("loop_"):
        return "ML-screened runs" if ("_screen_" in run or run.startswith("loop_g60")) else "unscreened runs (random / nearest-first)"
    return "other"


def distinct(X: np.ndarray, order: np.ndarray, r: float = NOVELTY) -> int:
    """Greedy count of designs at least r from every design already kept, in the given order."""
    kept = np.empty((0, X.shape[1]))
    for i in order:
        if len(kept) == 0 or np.min(np.linalg.norm(kept - X[i], axis=1)) >= r - EPS:
            kept = np.vstack([kept, X[i]])
    return len(kept)


def run_summary(rows: list[dict], dist: dict, pA, pL, base, start: dict, every: int = 60) -> dict:
    """One run: counts, front gain over the public front, front gain over the run's starting
    front (public + the shared non-loop passes every arm could see), and cumulative curves."""
    ok = [r for r in rows if r.get("ok")]
    ps = [r for r in ok if r["max_violation"] <= TOL]
    out = {"sims": len(rows), "crashed": len(rows) - len(ok), "passed": len(ps)}
    for key, dmap in dist.items():
        dv = np.array([dmap[r["id"]] if r.get("ok") and r["max_violation"] <= TOL else -1.0 for r in rows])
        A = np.array([r.get("aspect_ratio") or np.nan for r in rows]); L = np.array([r.get("L_gradB") or np.nan for r in rows])
        for th in (NOVELTY, STRICT):
            sA, sL, sHV = start[key, th]
            m = dv >= th
            out[f"novel_{th}_{key}"] = int(m.sum())
            out[f"gain_{th}_{key}"] = hypervolume(np.r_[pA, A[m]], np.r_[pL, L[m]]) - base
            out[f"gain_from_start_{th}_{key}"] = hypervolume(np.r_[sA, A[m]], np.r_[sL, L[m]]) - sHV
            cuts = list(range(every, len(rows), every)) + [len(rows)]
            out[f"curve_{th}_{key}"] = [[0, 0, 0.0]] + [
                [c, int(m[:c].sum()), hypervolume(np.r_[sA, A[:c][m[:c]]], np.r_[sL, L[:c][m[:c]]]) - sHV] for c in cuts]
        out[f"median_novelty_of_passes_{key}"] = float(np.median(dv[dv >= 0])) if (dv >= 0).any() else None
    return out


def main() -> None:
    T, pub = load_table(), load_public()
    pA, pL = pub["A"], pub["L"]
    base = hypervolume(pA, pL)

    ours = (T["source"] == "ours") & ~T["crash"] & (T["max_violation"] <= TOL)
    ids = T["id"].astype(str)
    d4 = np.full(len(ids), np.nan); d4[ours] = nearest_public(T["X"][ours])
    dall = np.full(len(ids), np.nan)
    dall[ours], d4_check, fpub = all_res_distance(T["X"][ours])
    worst = float(np.max(np.abs(d4_check - d4[ours])))
    assert worst < 1e-6, f"padded distance disagrees with families.nearest_public by {worst}"
    d4[ours], dall[ours] = snap(d4[ours]), snap(np.minimum(dall[ours], d4[ours]))

    runs = run_of_id()
    run = np.array([runs.get(i, "other") for i in ids])
    out = {"definitions": __doc__.split("Definitions")[1].split("    python")[0].strip(),
           "public_nfp3_4x4": {"designs": int(len(pA)), "hv": base, "front": front_points(pA, pL)},
           "full_public_front_hv": hypervolume(fpub["A"], fpub["L"]),
           "check_padded_vs_4x4_distance_max_abs_diff": worst}

    # Track B totals, both novelty definitions
    tot = {}
    for key, dist in (("d4", d4), ("d_all", dall)):
        for th in (NOVELTY, STRICT):
            m = ours & (dist >= th)
            tot[f"{key}_{th}"] = {
                "novel_passes": int(m.sum()),
                "hv_ours_alone": hypervolume(T["A"][m], T["L"][m]),
                "hv_public_plus_ours": hypervolume(np.r_[pA, T["A"][m]], np.r_[pL, T["L"][m]])}
    m = ours & (dall >= NOVELTY)
    tot["passes_in_table_any_novelty"] = int(ours.sum())
    tot["near_copies_of_hires_public"] = {f"{th}": int((ours & (d4 >= th) & (dall < th)).sum()) for th in (NOVELTY, STRICT)}
    order = np.flatnonzero(m)[np.argsort(T["A"][m])]
    tot["distinct_0.003"] = distinct(T["X"], order)
    m1 = ours & (dall >= STRICT)
    tot["distinct_0.01"] = distinct(T["X"], np.flatnonzero(m1)[np.argsort(T["A"][m1])])
    out["track_b"] = tot

    # context: the same designs against the public front at every resolution, and the full front
    n3 = fpub["nfp"] == 3
    out["context"] = {
        "public_nfp3_all_res": {"designs": int(n3.sum()), "hv": hypervolume(fpub["A"][n3], fpub["L"][n3]),
                                "hv_with_ours": hypervolume(np.r_[fpub["A"][n3], T["A"][m]], np.r_[fpub["L"][n3], T["L"][m]])},
        "full_public_front": {"hv": hypervolume(fpub["A"], fpub["L"]), "front": front_points(fpub["A"], fpub["L"]),
                              "hv_with_ours": hypervolume(np.r_[fpub["A"], T["A"][m]], np.r_[fpub["L"], T["L"][m]])}}

    # where the added 4x4 area comes from, by kind of method
    grp = np.array([group_of(r) for r in run])
    hv_all = tot["d_all_0.003"]["hv_public_plus_ours"]
    by = {}
    for g in sorted(set(grp[m])):
        gm = m & (grp == g)
        rest = m & (grp != g)
        by[g] = {"novel_passes": int(gm.sum()),
                 "gain_alone": hypervolume(np.r_[pA, T["A"][gm]], np.r_[pL, T["L"][gm]]) - base,
                 "gain_only_it_covers": hv_all - hypervolume(np.r_[pA, T["A"][rest]], np.r_[pL, T["L"][rest]])}
    # area attribution: on a grid of every breakpoint of both fronts, each cell's added area goes
    # to the kind of method whose design sets the combined front there
    A_all = np.r_[pA, T["A"][m]]; L_all = np.r_[pL, T["L"][m]]; G_all = np.r_[["public"] * len(pA), grp[m]]
    o = np.lexsort((-L_all, A_all)); best, xs, ys, gs = -np.inf, [], [], []
    for i in o:
        if L_all[i] > best:
            best = L_all[i]; xs.append(A_all[i]); ys.append(best); gs.append(G_all[i])
    xs, ys, gs = np.array(xs), np.array(ys), np.array(gs)
    pub_A = np.sort(pA); pub_best = np.maximum.accumulate(pL[np.argsort(pA)])
    grid = np.unique(np.r_[xs, pub_A, REF_A]); grid = grid[grid <= REF_A]
    kc = np.searchsorted(xs, grid[:-1], side="right") - 1
    kp = np.searchsorted(pub_A, grid[:-1], side="right") - 1
    comb = np.where(kc >= 0, ys[np.clip(kc, 0, None)], REF_L)
    setter = np.where(kc >= 0, gs[np.clip(kc, 0, None)], "public")
    pubv = np.where(kp >= 0, pub_best[np.clip(kp, 0, None)], REF_L)
    area = np.diff(grid) * np.clip(comb - pubv, 0, None)
    assert abs(area.sum() - (hv_all - base)) < 1e-9, (area.sum(), hv_all - base)
    for g in by:
        by[g]["share_of_added_area_on_front"] = float(area[setter == g].sum() / area.sum())
    out["track_b"]["by_method"] = by
    out["track_b"]["front_sources"] = [[float(a), float(l), str(g)] for a, l, g in zip(xs, ys, gs)]
    sims = {}
    GEN_REPAIR = ROOT / "data" / "gen" / "runs" / "repair.jsonl"
    for f in sorted(RUNS.glob("*.jsonl")) + [GEN_PILOT, GEN_REPAIR]:
        rows = ledger_rows(f)
        sims[{GEN_PILOT: "gen_pilot", GEN_REPAIR: "gen_repair"}.get(f, f.stem)] = {
            "sims": len(rows), "cpu_hours": sum(r.get("seconds") or 0 for r in rows) / 3600,
            "crashed": sum(not r["ok"] for r in rows)}
    out["track_b"]["simulations"] = {"total": sum(v["sims"] for v in sims.values()),
                                     "cpu_hours": sum(v["cpu_hours"] for v in sims.values()),
                                     "crashed": sum(v["crashed"] for v in sims.values()), "by_ledger": sims}
    allA, allL = np.r_[pA, T["A"][m]], np.r_[pL, T["L"][m]]
    out["track_b"]["front_with_ours"] = front_points(allA, allL)

    # per-run summaries for the loop arms
    d4map = {i: d for i, d in zip(ids[ours], d4[ours])}
    dallmap = {i: d for i, d in zip(ids[ours], dall[ours])}
    shared = ours & ~np.char.startswith(run.astype(str), "loop_")
    start = {}
    for key, dist in (("d4", d4), ("d_all", dall)):
        for th in (NOVELTY, STRICT):
            m = shared & (dist >= th)
            sA, sL = np.r_[pA, T["A"][m]], np.r_[pL, T["L"][m]]
            start[key, th] = (sA, sL, hypervolume(sA, sL))
    out["shared_start"] = {f"{k}_{th}": {"novel_passes": int((shared & (d >= th)).sum()), "hv": start[k, th][2]}
                           for k, d in (("d4", d4), ("d_all", dall)) for th in (NOVELTY, STRICT)}
    arms = {}
    for f in sorted(RUNS.glob("loop_*.jsonl")):
        rows = ledger_rows(f)
        missing = [r["id"] for r in rows if r.get("ok") and r["max_violation"] <= TOL and r["id"] not in d4map]
        assert not missing, f"{f.stem}: {len(missing)} passing designs missing from the table"
        arms[f.stem] = run_summary(rows, {"d4": d4map, "d_all": dallmap}, pA, pL, base, start)
    out["runs"] = arms

    # paper baseline, re-scored by us (data/seeded/runs/paper_baseline.jsonl)
    pb = [r for r in ledger_rows(RUNS / "paper_baseline.jsonl") if r["ok"] and r["max_violation"] <= TOL]
    bA, bL = np.array([r["aspect_ratio"] for r in pb]), np.array([r["L_gradB"] for r in pb])
    out["paper_baseline"] = {"feasible": len(pb), "hv": hypervolume(bA, bL), "points": front_points(bA, bL)}

    # Track A: Leif's designs, as snapshotted by track_a_snapshot.py (make_all.sh runs it first)
    snapfile = OUT / "track_a_designs.json"
    if not snapfile.exists():
        raise SystemExit("results/poster/track_a_designs.json is missing: run scripts/poster/track_a_snapshot.py")
    sa = json.loads(snapfile.read_text())
    aA = np.array([p[0] for p in sa["points"]]); aL = np.array([p[1] for p in sa["points"]])
    out["track_a"] = {"designs": sa["designs"], "hv": hypervolume(aA, aL), "front": front_points(aA, aL),
                      "source": f"{sa['ref']} @ {sa['commit'][:7]}"}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(out, indent=1))
    sel = np.flatnonzero(ours & (dall >= NOVELTY))
    with (OUT / "track_b_novel_passes.csv").open("w") as fh:
        fh.write("id,run,method_group,aspect_ratio,L_gradB,novelty_4x4,novelty_all_res\n")
        for i in sel[np.argsort(T["A"][sel])]:
            label = re.sub(r"_s\d+$", "", run[i])
            fh.write(f"{ids[i]},{label},{grp[i]},{T['A'][i]:.5f},{T['L'][i]:.5f},{d4[i]:.6f},{dall[i]:.6f}\n")

    print(f"public NFP-3 4x4 front {base:.3f}; full public front {out['full_public_front_hv']:.3f}")
    for k, v in tot.items():
        if isinstance(v, dict) and "novel_passes" in v:
            print(f"  {k:10s} {v['novel_passes']:5d} novel passes; ours alone {v['hv_ours_alone']:.3f}; "
                  f"public + ours {v['hv_public_plus_ours']:.3f}")
    print(f"  near-copies of higher-resolution public designs: {tot['near_copies_of_hires_public']}; "
          f"distinct (>= 0.003 apart): {tot['distinct_0.003']} of {tot['d_all_0.003']['novel_passes']}, "
          f"strict {tot['distinct_0.01']} of {tot['d_all_0.01']['novel_passes']}")
    c = out["context"]
    print(f"  context: NFP-3 all-res public {c['public_nfp3_all_res']['hv']:.3f} -> {c['public_nfp3_all_res']['hv_with_ours']:.3f}; "
          f"full public {c['full_public_front']['hv']:.3f} -> {c['full_public_front']['hv_with_ours']:.3f}")
    for g, v in by.items():
        print(f"  {g:42s} {v['novel_passes']:5d} designs; alone +{v['gain_alone']:.3f}; only it covers "
              f"+{v['gain_only_it_covers']:.3f}; share of added area on the front {v['share_of_added_area_on_front']:.0%}")
    print(f"  {out['track_b']['simulations']['total']} simulations, {out['track_b']['simulations']['cpu_hours']:.0f} CPU-h")
    print(f"paper baseline {out['paper_baseline']['hv']:.3f} ({len(pb)} feasible); "
          f"Track A {out['track_a']['hv']:.3f} ({out['track_a']['designs']} designs, {out['track_a']['source']})")


if __name__ == "__main__":
    main()
