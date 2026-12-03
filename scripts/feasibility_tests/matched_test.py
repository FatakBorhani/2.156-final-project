"""Test 23: does the ML help Track A? A matched-budget comparison, repeated over seeds.

Tests 11 and 12 compared the no-ML chain with conditional-VAE starts once each. Here the
comparison is repeated cleanly:

- Same knowledge. Both arms see only what existed before Test 11: the dataset and our
  Tests 7-10 simulations. Each aspect-ratio target is run on its own (no chaining).
- Same finisher (Test 9's multi-fidelity finisher), stopping at the first design feasible
  at the target.
- Same high-fidelity budget. The plain arm gets MAXIT finisher iterations (1 + 3*MAXIT
  high-fidelity runs). The ML arm pays for its very-low-fidelity screen and TOP_HI
  high-fidelity checks out of the same budget, so its finisher gets fewer iterations.

Arms:
  plain: start from the known design closest to feasible at the target; finish.
  ml:    train the conditional VAE (Test 12's model, beta 0.5) with this seed, generate
         320 starts at the target, screen them with very low fidelity, check the best
         TOP_HI at high fidelity, finish from the best.

Seeds change the cheap search in both arms, and the VAE's training and samples in the ML arm.

    python scripts/feasibility_tests/matched_test.py           # ~10-13 h
    python scripts/feasibility_tests/matched_test.py --dry     # plumbing check
    python scripts/feasibility_tests/matched_test.py --report  # re-plot only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import constellaration.optimization.augmented_lagrangian_runner  # noqa: F401, E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import gen_test as gt  # noqa: E402
import multifid_test as mf  # noqa: E402
from chain_test import AR_TOL, W_OBJ, feasible_at, gap_at, step_name  # noqa: E402
from common import ROOT  # noqa: E402
from front_test import read  # noqa: E402

TARGETS = [11.5, 11.0]
SEEDS = [1, 2, 3]
MAXIT = 20                    # plain arm: 1 + 3*20 = 61 high-fidelity runs
TOP_HI = 4                    # ML arm: 4 checks + 1 start + 3*ML_MAXIT
ML_MAXIT = (1 + 3 * MAXIT - TOP_HI - 1) // 3   # = 18 -> 59 high-fidelity runs (never more than plain)
BETA = 0.5                    # Test 12's choice (its decoder followed the aspect-ratio condition best)
OUT = ROOT / "results" / "feasibility_tests"
SOURCES = ["multifid_ledger.jsonl", "front_ledger.jsonl"]  # Tests 9-10, as Test 11's chain used


def paths(dry: bool) -> Path:
    d = ROOT / "data" / "feasibility_tests" / ("matched_dry" if dry else "matched")
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_name(arm: str, ar: float, seed: int) -> str:
    return f"{arm}_{step_name(ar)}_s{seed}"


def complete(ledger: Path, ar: float, maxit: int) -> bool:
    rows = read(ledger)
    return (any(r["kind"] == "hi" and r["ok"] and feasible_at(r, ar) for r in rows)
            or sum(r["kind"] == "iteration" for r in rows) >= maxit)


def fresh(ledger: Path) -> None:
    """An interrupted run restarts from scratch so its budget stays clean; keep the partial."""
    if ledger.exists():
        k = 1
        while ledger.with_suffix(f".partial{k}").exists():
            k += 1
        ledger.rename(ledger.with_suffix(f".partial{k}"))


def finish(name: str, bjson: str, ar: float, seed: int, maxit: int, dry: bool, ledger: Path) -> None:
    mf.AR_BOUND, mf.AR_FEAS_TOL, mf.W_OBJ, mf.STOP_ON_FEASIBLE = ar, AR_TOL * ar, W_OBJ, True
    mf.MAXIT, mf.RNG_SEED = (2 if dry else maxit), 1000 + seed
    mf.run_start(name, bjson, dry, ledger)


# ------------------------------------------------------------------------------ plain arm
def plain_start(ar: float) -> dict:
    rows = [r for s in SOURCES for r in read(ROOT / "data" / "feasibility_tests" / s)]
    return min((r for r in rows if r["kind"] == "hi" and r["ok"]), key=lambda r: gap_at(r, ar))


def run_plain(ar: float, seed: int, dry: bool, starts: dict) -> None:
    name = run_name("plain", ar, seed)
    ledger = paths(dry) / f"{name}.jsonl"
    if complete(ledger, ar, 2 if dry else MAXIT):
        print(f"[{name}] done", flush=True)
        return
    fresh(ledger)
    s = starts[ar]
    print(f"[{name}] start gap {gap_at(s, ar):.4f} (worst {s['worst']:.4f}, AR {s['aspect_ratio']:.2f})", flush=True)
    finish(name, s["boundary"], ar, seed, MAXIT, dry, ledger)


# ------------------------------------------------------------------------------ ML arm
class Generator:
    """Test 12's conditional VAE, retrained per seed; the training data is loaded once."""

    def __init__(self, dry: bool):
        import pandas as pd

        from compression_test import GlobalScaler
        self.dry = dry
        self.X, self.C, _, self.cols, _ = gt.training_data()
        self.scaler = GlobalScaler().fit(pd.DataFrame(self.X, columns=self.cols))
        self.S = self.scaler.transform(self.X)
        self.feas = read(OUT / "front_feasible_designs.jsonl")   # Test 10's feasible designs
        self.template = self.feas[0]["boundary"]
        cal = json.loads((OUT / "gen_model.json").read_text())["ar_calibration"]  # geometry only
        self.fit = (cal["slope"], cal["intercept"])

    def candidates(self, seed: int) -> list[dict]:
        from search_test import to_boundary_json
        path = paths(self.dry) / f"ml_candidates_s{seed}.jsonl"
        if path.exists():
            return read(path)
        t0 = time.time()
        gt.SEED = seed
        rng = np.random.default_rng(seed)
        train = np.setdiff1d(np.arange(len(self.S)), rng.choice(len(self.S), 1000, replace=False))
        m = gt.CVAE(self.S.shape[1], self.C.shape[1], BETA)
        info = m.fit(self.S[train], self.C[train], gt.EPOCHS)  # full training even dry: 2 epochs gives unsolvable shapes
        print(f"[ml s{seed}] VAE trained: {info} ({time.time() - t0:.0f} s)", flush=True)
        fx = np.array([gt.boundary_vec(f["boundary"], self.cols) for f in self.feas])
        fc = gt.cond(np.array([f["violations"] for f in self.feas])[:, gt.PKG_TO_DATASET],
                     np.array([f["aspect_ratio"] for f in self.feas]), np.array([f["L_gradB"] for f in self.feas]))
        fz = m.encode(self.scaler.transform(fx), fc)
        n_edit, n_prior = (8, 8) if self.dry else (gt.N_EDIT, gt.N_PRIOR)
        out = []
        for ar in (TARGETS[:1] if self.dry else TARGETS):
            rows = []
            for mode, n in [("edit", n_edit), ("prior", n_prior)]:
                if mode == "edit":
                    z = fz[rng.integers(len(fz), size=n)] + gt.EDIT_NOISE * rng.standard_normal((n, gt.K))
                    lg = np.full(n, 8.5)
                else:
                    z = rng.standard_normal((n, gt.K))
                    lg = rng.uniform(6, 10, n)
                c = gt.cond(np.full((n, 5), gt.V_TARGET), np.full(n, ar), lg)
                bjs = [to_boundary_json(x, self.cols, self.template)
                       for x in self.scaler.inverse_transform(m.decode(z, c))]
                geo = np.polyval(self.fit, gt.geo_aspect_ratio(bjs))
                rows += [{"id": f"ml_{step_name(ar)}_s{seed}_{mode}_{i}", "ar_limit": ar, "mode": mode,
                          "geo_ar": float(a), "boundary": bj} for i, (bj, a) in enumerate(zip(bjs, geo))]
            keep = [r for r in rows if np.isfinite(r["geo_ar"]) and abs(r["geo_ar"] - ar) <= gt.AR_WINDOW]
            print(f"[ml s{seed} {step_name(ar)}] generated {len(rows)}, kept {len(keep)}", flush=True)
            out += keep
        with open(path, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        return out


def run_ml(ar: float, seed: int, dry: bool, gen: Generator) -> None:
    from evaluate import evaluate_designs

    name = run_name("ml", ar, seed)
    ledger = paths(dry) / f"{name}.jsonl"
    if complete(ledger, ar, 2 if dry else ML_MAXIT):
        print(f"[{name}] done", flush=True)
        return
    cands = [c for c in gen.candidates(seed) if c["ar_limit"] == ar]
    by_id = {c["id"]: c for c in cands}
    evals = paths(dry) / f"ml_eval_s{seed}.jsonl"
    vlo = evaluate_designs(cands, evals, fidelity="very_low_fidelity")
    ok = sorted((gap_at({"worst": r["max_violation"], "aspect_ratio": r["aspect_ratio"]}, ar), r["id"])
                for r in vlo if r["ok"] and r["id"] in by_id)
    picks = [by_id[i] for _, i in ok[:(2 if dry else TOP_HI)]]
    hi = [r for r in evaluate_designs(picks, evals, fidelity="high_fidelity") if r["ok"]]
    if not hi:
        print(f"[{name}] no screened design solved at high fidelity", flush=True)
        return
    g, i = min((gap_at({"worst": r["max_violation"], "aspect_ratio": r["aspect_ratio"]}, ar), r["id"]) for r in hi)
    fresh(ledger)
    print(f"[{name}] screened {len(vlo)}, start gap {g:.4f} ({i})", flush=True)
    finish(name, by_id[i]["boundary"], ar, seed, ML_MAXIT, dry, ledger)


# ------------------------------------------------------------------------------ report
def trace(arm: str, ar: float, seed: int, dry: bool) -> dict:
    """Best gap at the target so far vs. high-fidelity runs spent (screen checks first for ML)."""
    d = paths(dry)
    pre_hi, pre_vlo = [], 0
    if arm == "ml":
        cands = {c["id"] for c in read(d / f"ml_candidates_s{seed}.jsonl") if c["ar_limit"] == ar}
        ev = [r for r in read(d / f"ml_eval_s{seed}.jsonl") if r["id"] in cands]
        pre_vlo = sum(r["fidelity"] == "very_low_fidelity" for r in ev)
        pre_hi = [r for r in ev if r["fidelity"] == "high_fidelity"]
    rows = read(d / f"{run_name(arm, ar, seed)}.jsonl")
    gaps, best, hit, vlo_at_hit, n_vlo = [], np.inf, None, None, pre_vlo
    for r in pre_hi:
        if r["ok"]:
            best = min(best, gap_at({"worst": r["max_violation"], "aspect_ratio": r["aspect_ratio"]}, ar))
        gaps.append(best)
    feas_lgb = []
    for r in rows:
        if r["kind"] in ("oracle", "start_vlo"):
            n_vlo += 1
        if r["kind"] != "hi":
            continue
        if r["ok"]:
            best = min(best, gap_at(r, ar))
            if feasible_at(r, ar):
                feas_lgb.append(r["L_gradB"])
                if hit is None:
                    hit, vlo_at_hit = len(gaps) + 1, n_vlo
        gaps.append(best)
    return {"hi_runs": len(gaps), "very_low_runs": n_vlo, "best_gap": gaps, "reached": hit is not None,
            "hi_runs_to_feasible": hit, "very_low_runs_to_feasible": vlo_at_hit,
            "final_gap": float(best) if np.isfinite(best) else None,
            "L_gradB_feasible": max(feas_lgb) if feas_lgb else None,
            "start_gap": gaps[len(pre_hi)] if len(gaps) > len(pre_hi) else None}


def report(dry: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag = "_dry" if dry else ""
    targets, seeds = (TARGETS[:1], SEEDS[:1]) if dry else (TARGETS, SEEDS)
    summary = {"budget_hi": {"plain": 1 + 3 * MAXIT, "ml": TOP_HI + 1 + 3 * ML_MAXIT}, "targets": {}}
    colors = {"plain": "#9a5b13", "ml": "#1f6fd1"}
    labels = {"plain": "no ML (closest known design)", "ml": "cVAE starts + screen"}
    fig, axs = plt.subplots(1, len(targets), figsize=(4.6 * len(targets), 3.6), squeeze=False)
    for ax, ar in zip(axs[0], targets):
        tsum = {}
        for arm in ("plain", "ml"):
            runs = {}
            for s in seeds:
                if (paths(dry) / f"{run_name(arm, ar, s)}.jsonl").exists():
                    runs[s] = trace(arm, ar, s, dry)
            for j, (s, t) in enumerate(runs.items()):
                g = np.clip(t["best_gap"], 1e-3, None)
                ax.step(np.arange(1, len(g) + 1), g, where="post", color=colors[arm], lw=1.6, alpha=0.85,
                        label=labels[arm] if j == 0 else None)
                if t["reached"]:
                    ax.plot(t["hi_runs_to_feasible"], g[t["hi_runs_to_feasible"] - 1], "o", color=colors[arm], ms=6)
            hits = [t["hi_runs_to_feasible"] for t in runs.values() if t["reached"]]
            tsum[arm] = {"seeds_run": len(runs), "reached": len(hits),
                         "hi_runs_to_feasible": hits,
                         "median_hi_runs_to_feasible": float(np.median(hits)) if hits else None,
                         "final_gaps": [t["final_gap"] for t in runs.values()],
                         "start_gaps": [t["start_gap"] for t in runs.values()],
                         "L_gradB_feasible": [t["L_gradB_feasible"] for t in runs.values()],
                         "runs": {str(s): {k: v for k, v in t.items() if k != "best_gap"} for s, t in runs.items()}}
        summary["targets"][step_name(ar)] = tsum
        ax.axhline(0.01, color="k", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("high-fidelity simulations spent")
        ax.set_ylabel("best distance to feasible")
        ax.set_title(f"aspect ratio ≤ {ar:g}: reached "
                     f"{tsum['plain']['reached']}/{tsum['plain']['seeds_run']} no ML, "
                     f"{tsum['ml']['reached']}/{tsum['ml']['seeds_run']} ML", fontsize=9)
    axs[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"matched{tag}.png", dpi=150)
    (OUT / f"matched{tag}.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary["targets"].items():
        for arm, a in v.items():
            print(k, arm, {kk: a[kk] for kk in ("seeds_run", "reached", "hi_runs_to_feasible", "final_gaps",
                                                 "start_gaps")})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not a.report:
        targets, seeds = (TARGETS[:1], SEEDS[:1]) if a.dry else (TARGETS, SEEDS)
        starts = {ar: plain_start(ar) for ar in targets}
        gen = Generator(a.dry)
        for ar in targets:          # the easier target first, so a full comparison exists early
            for s in seeds:
                run_plain(ar, s, a.dry, starts)
                run_ml(ar, s, a.dry, gen)
                report(a.dry)
    report(a.dry)


if __name__ == "__main__":
    main()
