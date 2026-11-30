"""The screen's predicted pass rate vs the real pass rate, for each way of proposing designs.

Like for like: every row is unscreened designs scored by the same frozen screening model
(data/gen/screen.pkl, the one the generator pilot used) and then simulated at high fidelity.
  generators  the generator pilot (results/generators/trade_study.json "pilot": 40-60 random
              novel picks each; predicted = mean P(pass) x (1 - P(crash)) recorded at proposal)
  blending    the random wide-blend picks (loop_w60_random, seeds 30-32), excluding the 60 that
              were in the screen's training snapshot, scored here with the same model
Drawn at poster size (11 x 5 in) in the poster draft's colors.

    python scripts/poster/fig_generators.py
"""

from __future__ import annotations

import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from style import ROOT, save

sys.path[:0] = [str(ROOT / "scripts" / "seeded"), str(ROOT / "scripts")]
import gen_study as S  # noqa: E402
from shapes import to_vector  # noqa: E402

PRED, REAL, INK = "#a9c8ee", "#1f4e8c", "#1a1a1a"
ROWS = [  # label, trade_study pilot key (None = blending)
    ("Blending (no model)", None),
    ("PCA + Gaussian mixture", "gmm_k16_n16"),
    ("VAE", "vae_z32_b0.1"),
    ("Conditional VAE", "cvae_z8_b0.1"),
    ("Diffusion from noise", "diff_w256_s3k"),
    ("Diffusion, half noise", "diff_w256_s3k_t0.5"),
    ("Diffusion edit (SDEdit)", "diff_w256_s3k_edit0.1"),
    ("Conditional diffusion", "cdiff_w256_s3k"),
]


def blending() -> tuple[float, float, int]:
    snap = set(np.load(ROOT / "data/gen/snapshot/train.npz", allow_pickle=True)["id"].astype(str))
    picks = {}
    for f in sorted(glob.glob(str(ROOT / "data/seeded/loop_w60_random_s3*_r*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["id"] not in snap:
                picks[r["id"]] = r["boundary"]
    sims = {}
    for f in sorted(glob.glob(str(ROOT / "data/seeded/runs/loop_w60_random_s3*.jsonl"))):
        for r in map(json.loads, open(f)):
            if r.get("fidelity") == "high_fidelity" and r["id"] in picks:
                sims[r["id"]] = bool(r.get("ok") and r["max_violation"] <= 0.01)
    ids = sorted(sims)
    p = S.judge()["screen"].predict(np.array([to_vector(picks[i]) for i in ids]))
    pred = float(np.mean(p["p_pass"] * (1 - p["p_crash"])))
    return pred, float(np.mean([sims[i] for i in ids])), len(ids)


def main() -> None:
    pilot = json.loads((ROOT / "results/generators/trade_study.json").read_text())["pilot"]
    rows = []
    for label, key in ROWS:
        if key is None:
            pred, real, n = blending()
        else:
            g = pilot[key]
            pred, real, n = g["predicted_pass_rate"], g["passed"] / g["simulated"], g["simulated"]
        rows.append((label, 100 * pred, 100 * real, n))
        print(f"{label:26s} predicted {100 * pred:5.1f}%  real {100 * real:5.1f}%  n = {n}")

    plt.rcParams.update({"font.size": 16, "xtick.labelsize": 15, "ytick.labelsize": 16, "axes.labelsize": 16})
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    for yi, (label, pred, real, n) in zip(y, rows):
        ax.barh(yi + h / 2, pred, height=h, color=PRED)
        ax.barh(yi - h / 2, real, height=h, color=REAL)
        ax.text(pred + 1, yi + h / 2, f"{pred:.0f}%", va="center", fontsize=14, color=INK)
        ax.text(real + 1, yi - h / 2, f"{real:.0f}%", va="center", fontsize=14, color=INK, fontweight="bold")
    ax.set_yticks(y, [f"{lab}  (n = {n:,})" for lab, _, _, n in rows])
    ax.set_xlim(0, 105); ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of designs, %")
    ax.xaxis.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PRED), plt.Rectangle((0, 0), 1, 1, color=REAL)],
              labels=["the screen's predicted pass rate", "real pass rate (simulated)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=14.5, frameon=False)
    save(fig, "generators_pred_vs_real")


if __name__ == "__main__":
    main()
