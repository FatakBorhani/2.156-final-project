"""In-context foundation-model baseline for the screen: TabPFN vs. the boosted trees.

Same test as screen_compare.py's "blends" split, where six models ranked held-out blends
with AUC 0.92-0.96: train on the table without the wide blend arms (loop_w60_*), score a random
600 of the 2,880 blends they simulated (all three models on the same 600). Metrics as there: pass AUC, predicted vs. actual pass rate,
and the pass rate of the quarter ranked highest.

TabPFN v2 is meant for up to ~10,000 context rows, but on a Mac only ~5,000 fit (CPU ran
out of 48 GB; the GPU caps a tensor at 2^31 entries), so it gets a 5,000-row sample of the
training rows (drawn by the screen's row weights, which balance public families). The
trees are fitted on that same sample and on all rows (the latter should reproduce
screen_compare's hgb result), so the comparison separates the model from the data budget.

Needs only numpy, scikit-learn and tabpfn==2.0.9 (newer versions need a licence sign-in):

    python screen_tabpfn.py --data <folder with train.npz and loop_w60_*.jsonl> [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

TOL, N_CTX, SEED = 0.01, 5_000, 0
HGB = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, random_state=0)   # as in screen.py


def load(folder: Path) -> dict:
    with np.load(folder / "train.npz", allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    w = np.ones(len(t["X"]))
    pub = t["source"] == "public"
    sizes = np.bincount(t["family"][pub])
    w[pub] = (pub.sum() / len(sizes)) / sizes[t["family"][pub]]   # as in screen.load_table
    t["weight"] = w
    files = sorted(folder.glob("loop_w60_*.jsonl"))
    w60 = {json.loads(x)["id"] for f in files for x in f.open()}
    t["w60"] = np.isin(t["id"].astype(str), list(w60))
    t["n_files"] = len(files)
    return t


def evaluate(p: np.ndarray, y: np.ndarray) -> dict:   # as in screen_compare.evaluate
    top = np.argsort(-p)[: max(1, len(p) // 4)]
    return {"n": int(len(y)), "actual": round(float(y.mean()), 3), "predicted": round(float(p.mean()), 3),
            "auc": round(float(roc_auc_score(y, p)), 3), "top_quarter_pass": round(float(y[top].mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with train.npz and loop_w60_*.jsonl")
    ap.add_argument("--out", type=Path, default=Path("screen_tabpfn.json"))
    ap.add_argument("--n-test", type=int, default=600, help="random held-out blends to score (TabPFN is slow)")
    a = ap.parse_args()
    t = load(a.data)
    ok = ~t["crash"]
    y = t["max_violation"] <= TOL
    train, test = np.flatnonzero(ok & ~t["w60"]), np.flatnonzero(ok & t["w60"])
    rng = np.random.default_rng(SEED)
    test = np.sort(rng.choice(test, min(a.n_test, len(test)), replace=False))
    ctx = rng.choice(train, min(N_CTX, len(train)), replace=False, p=t["weight"][train] / t["weight"][train].sum())
    src = dict(zip(*[x.tolist() for x in np.unique(t["source"][ctx], return_counts=True)]))
    print(f"{t['n_files']} loop_w60 files; train rows {len(train):,}, context {len(ctx):,} {src}, "
          f"held-out blends {len(test):,} ({y[test].mean():.0%} pass)", flush=True)

    res = {"n_train": int(len(train)), "n_context": int(len(ctx)), "context_sources": src, "models": {}}

    def report(name, p, t0):
        r = evaluate(p, y[test]) | {"seconds": round(time.time() - t0)}
        res["models"][name] = r
        print(f"{name:24s} AUC {r['auc']:.3f}  predicted {r['predicted']:.0%} vs actual {r['actual']:.0%}  "
              f"top quarter {r['top_quarter_pass']:.0%}  ({r['seconds']} s)", flush=True)

    t0 = time.time()
    m = HistGradientBoostingClassifier(**HGB).fit(t["X"][train], y[train], sample_weight=t["weight"][train])
    report("trees, all rows", m.predict_proba(t["X"][test])[:, 1], t0)
    t0 = time.time()
    m = HistGradientBoostingClassifier(**HGB).fit(t["X"][ctx], y[ctx])
    report("trees, same 5k sample", m.predict_proba(t["X"][test])[:, 1], t0)
    t0 = time.time()
    import torch
    from tabpfn import TabPFNClassifier
    # on a Mac the GPU ("mps") with memory saving on is the only setting that fits; CPU ran out of 48 GB
    dev = "mps" if torch.backends.mps.is_available() else "auto"
    m = TabPFNClassifier(device=dev, ignore_pretraining_limits=True, memory_saving_mode=True,
                         random_state=SEED).fit(t["X"][ctx], y[ctx])
    p = []
    for k, c in enumerate(np.array_split(test, len(test) // 200 + 1)):
        p.append(m.predict_proba(t["X"][c])[:, 1])
        print(f"  TabPFN chunk {k + 1}: {sum(map(len, p))}/{len(test)} scored, {time.time() - t0:.0f} s", flush=True)
    p = np.concatenate(p)
    report("TabPFN, 5k sample", p, t0)
    a.out.write_text(json.dumps(res, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
