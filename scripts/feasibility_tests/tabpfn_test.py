"""Test 24: does an in-context foundation model screen near-feasible designs better? (offline)

Not run: the in-context baseline the feedback asked for concerns Track B's screen, and is in
scripts/seeded/screen_tabpfn.py (results/seeded/screen_tabpfn.json). Kept for reference.

Test 17's surrogate (an MLP ensemble) ranked its generator samples poorly at very low
fidelity: Spearman -0.05 between predicted and true gap for raw diffusion samples. This
test asks whether TabPFN (v2, in-context learning, no training) or gradient-boosted trees
do better on the same samples, given the same knowledge. No new simulations are run.

- Training data: exactly what Test 17's surrogate saw (diffusion2_test's ledger lists),
  80 boundary coefficients -> 5 violations, aspect ratio, L_gradB.
- In-distribution check: a random 10% of our high-fidelity rows, held out.
- Hard check: Test 17's 540 generator samples, scored by their very-low-fidelity
  simulations (the comparison behind the -0.05).
- TabPFN v2 takes up to ~10,000 context rows, so it gets a 10,000-row subset (all our
  high-fidelity rows, then ours at very low fidelity, then dataset rows); the trees are
  fitted on that subset and on everything.

Two environments, because TabPFN needs torch and the stellarator env has none:

    stellarator/bin/python scripts/feasibility_tests/tabpfn_test.py --export   # data -> npz
    <tabpfn venv>/bin/python scripts/feasibility_tests/tabpfn_test.py           # fit + report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "data" / "feasibility_tests"
OUT = ROOT / "results" / "feasibility_tests"
NPZ = DATA / "tabpfn_data.npz"
N_CTX, SEED, TOP = 10_000, 0, 4
V_LO, V_HI = -0.5, 3.0


def export() -> None:
    sys.path[:0] = [str(HERE), str(HERE.parent)]
    import diffusion2_test  # noqa: F401  (sets Test 17's ledger lists on diffusion_test)
    import diffusion_test as dt
    from common import load_designs
    from front_test import read
    from gen_test import PKG_TO_DATASET, boundary_vec

    X, _, _, _ = load_designs(3)
    cols = list(X.columns)
    Xa, Va, A, L, F, O = dt.training_data(cols)
    cands = {c["id"]: c for c in read(DATA / "diffusion2_candidates.jsonl")}
    ev = [r for r in read(DATA / "diffusion2_eval_ledger.jsonl")
          if r["id"] in cands and r["fidelity"] == "very_low_fidelity" and r["ok"]]
    c = [cands[r["id"]] for r in ev]
    np.savez_compressed(
        NPZ, X=Xa, V=Va, A=A, L=L, F=F, O=O,
        tX=np.vstack([boundary_vec(x["boundary"], cols) for x in c]),
        tV=np.array([np.asarray(list(r["violations"].values()), float)[PKG_TO_DATASET] for r in ev]),
        tA=np.array([r["aspect_ratio"] for r in ev]), tL=np.array([r["L_gradB"] for r in ev]),
        t_art=np.array([x["ar_t"] for x in c]), t_lgt=np.array([x["lg_t"] for x in c]),
        t_arm=np.array([x["arm"] for x in c]), t_target=np.array([x["target"] for x in c]),
        t_mlp_gap=np.array([x["pred_gap"] for x in c]))
    print(f"saved {NPZ}: train {len(Xa):,} ({int(O.sum()):,} ours, {int(((O == 1) & (F == 0)).sum()):,} "
          f"high fidelity), test {len(ev)}")


def gap(worst, ar, lg, ar_t, lg_t):
    return np.maximum.reduce([worst, (ar - ar_t) / ar_t, (lg_t - lg) / lg_t])


def worst_of(V):
    return np.clip(V, 0, None).max(1)


def fit_predict(kind, Xtr, Ytr, w, Xte_list):
    """One regressor per output; returns a list of (n, 7) predictions, one per test matrix."""
    outs = [np.zeros((len(x), Ytr.shape[1])) for x in Xte_list]
    for j in range(Ytr.shape[1]):
        if kind == "tabpfn":
            from tabpfn import TabPFNRegressor
            m = TabPFNRegressor(device="cpu", ignore_pretraining_limits=True, random_state=SEED)
            m.fit(Xtr, Ytr[:, j])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=63,
                                              l2_regularization=1e-3, random_state=SEED)
            m.fit(Xtr, Ytr[:, j], sample_weight=w)
        for o, x in zip(outs, Xte_list):
            o[:, j] = m.predict(x)
    return outs


def main() -> None:
    from scipy.stats import spearmanr

    d = dict(np.load(NPZ, allow_pickle=False))
    X, V, A, L, F, O = d["X"], d["V"], d["A"], d["L"], d["F"], d["O"]
    rng = np.random.default_rng(SEED)
    hi = np.where((O == 1) & (F == 0))[0]
    val = rng.choice(hi, len(hi) // 10, replace=False)
    pool = np.setdiff1d(np.arange(len(X)), val)
    Y = np.column_stack([np.clip(V, V_LO, V_HI), np.clip(A, 3, 25), np.clip(L, 0, 25)])
    worst = worst_of(V)
    w = 1.0 + 4.0 * (worst < 0.5) + 10.0 * ((O == 1) & (F == 0))  # Test 17's surrogate weights

    # context subset: ours at high fidelity, then ours at very low fidelity, then dataset rows
    order = []
    for m in ((O == 1) & (F == 0), (O == 1) & (F == 1), O == 0):
        idx = np.intersect1d(pool, np.where(m)[0])
        order.append(rng.permutation(idx))
    ctx = np.concatenate(order)[:N_CTX]
    print(f"train pool {len(pool):,}, context {len(ctx):,} "
          f"({int(np.isin(ctx, hi).sum()):,} ours high fidelity), val {len(val)}, test {len(d['tX'])}", flush=True)

    tX = d["tX"]
    t_true_gap = gap(worst_of(d["tV"]), d["tA"], d["tL"], d["t_art"], d["t_lgt"])
    t_true_worst = worst_of(d["tV"])
    arms = sorted(set(d["t_arm"]))
    models = {"trees_all": ("trees", pool), "trees_ctx": ("trees", ctx), "tabpfn_ctx": ("tabpfn", ctx)}
    res = {"n_train_pool": int(len(pool)), "n_context": int(len(ctx)), "n_val": int(len(val)),
           "n_test": int(len(tX)), "models": {}}

    def rho(a, b):
        return float(spearmanr(a, b)[0]) if len(a) > 2 else None

    def scores(pg, pw):
        r = {"val": None, "test_all": {"gap_spearman": rho(pg, t_true_gap), "worst_spearman": rho(pw, t_true_worst)}}
        for arm in arms:
            k = d["t_arm"] == arm
            r[arm] = {"n": int(k.sum()), "gap_spearman": rho(pg[k], t_true_gap[k]),
                      "worst_spearman": rho(pw[k], t_true_worst[k])}
        # screening value: true gap of each target's TOP picks by predicted gap
        picks = []
        for t in sorted(set(d["t_target"])):
            k = np.where(d["t_target"] == t)[0]
            picks += list(t_true_gap[k[np.argsort(pg[k])[:TOP]]])
        r["top_picks_true_gap_median"] = float(np.median(picks))
        r["top_picks_true_gap_best"] = float(np.min(picks))
        return r

    # Test 17's own surrogate, as recorded at the time (gap only)
    res["models"]["mlp_test17"] = scores(d["t_mlp_gap"], d["t_mlp_gap"])
    res["models"]["mlp_test17"]["note"] = "recorded pred_gap; worst_spearman uses the same gap"
    rand = []
    for t in sorted(set(d["t_target"])):
        rand.append(np.median(t_true_gap[d["t_target"] == t]))
    res["random_pick_true_gap_median"] = float(np.median(rand))

    for name, (kind, rows) in models.items():
        t0 = time.time()
        pv, pt = fit_predict(kind, X[rows], Y[rows], w[rows], [X[val], tX])
        vw, tw = np.clip(pv[:, :5], 0, None).max(1), np.clip(pt[:, :5], 0, None).max(1)
        pg = gap(tw, pt[:, 5], pt[:, 6], d["t_art"], d["t_lgt"])
        r = scores(pg, tw)
        r["val"] = {"worst_spearman": rho(vw, worst[val]), "worst_mae": float(np.abs(vw - worst[val]).mean()),
                    "ar_mae": float(np.abs(pv[:, 5] - A[val]).mean()), "lgb_mae": float(np.abs(pv[:, 6] - L[val]).mean())}
        r["test_worst_mae"] = float(np.abs(tw - t_true_worst).mean())
        r["seconds"] = round(time.time() - t0)
        res["models"][name] = r
        print(name, json.dumps(r), flush=True)
    (OUT / "tabpfn.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "tabpfn.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    export() if a.export else main()
