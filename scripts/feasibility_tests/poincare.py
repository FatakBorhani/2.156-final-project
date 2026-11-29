"""Poincare plots of the coil field for the viability finalists (stage 5).

Field lines of the best stage-4 coil set (coil_check.py, protocol v2; lengths in units of the minor
radius a) are traced from points running up through the plasma at phi = 0 and plotted at three toroidal angles in a
half period, over the target plasma boundary. This shows whether the coils alone make nested flux
surfaces filling the target plasma, or islands and chaos near the edge. Vacuum field only (no
plasma current), which is how the coils were designed.

    python scripts/feasibility_tests/poincare.py 5a09ab9d5d 83a1dd68e0 025a48ab59

Writes results/feasibility_tests/poincare_<id>.png and data/feasibility_tests/poincare_ledger.jsonl.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import coil_check as cc  # noqa: E402
import resolution_check as rc  # noqa: E402

LEDGER = rc.DATA / "poincare_ledger.jsonl"
NLINES = 16
TRANSITS = 400


def best_coils(i: str) -> dict:
    rows = [r for r in rc.read(cc.LEDGER) if r["id"] == i and r.get("ok") and r.get("protocol") == "v2"
            and r["valid"]]
    return min(rows, key=lambda r: r["bn_mean"])


def section(b: dict, a: float, phi: float, n: int = 256):
    """Boundary cross-section (R, Z) at toroidal angle phi, in units of a."""
    rcos, zsin = np.array(b["r_cos"]) / a, np.array(b["z_sin"]) / a
    mm = np.arange(rcos.shape[0])[:, None]
    nn = (np.arange(rcos.shape[1]) - (rcos.shape[1] - 1) // 2)[None, :]
    th = np.linspace(0, 2 * np.pi, n)
    ang = mm[None] * th[:, None, None] - nn[None] * b["n_field_periods"] * phi
    return np.sum(rcos[None] * np.cos(ang), axis=(1, 2)), np.sum(zsin[None] * np.sin(ang), axis=(1, 2))


def run(i: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simsopt import load
    from simsopt.field import InterpolatedField, compute_fieldlines
    from simsopt.field import (MaxRStoppingCriterion, MaxZStoppingCriterion, MinRStoppingCriterion,
                               MinZStoppingCriterion)

    t0 = time.perf_counter()
    d = next(x for x in rc.designs() if x["id"] == i)
    b = json.loads(d["boundary"])
    nfp = b["n_field_periods"]
    c = best_coils(i)
    a = c["minor_radius"]
    stem = cc.COILS / f"{i}_d{c['d']:g}_n{c['ncoils']}_s{c['start']}_{cc.PROTOCOL}"
    bs = load(str(stem) + ".json")

    phis = [0.0, np.pi / (2 * nfp), np.pi / nfp]
    secs = [section(b, a, p) for p in phis]
    Rall = np.concatenate([s[0] for s in secs])
    Zall = np.concatenate([s[1] for s in secs])
    pad = 1.0
    rr = (Rall.min() - pad, Rall.max() + pad, 32)
    zz = (0.0, np.abs(Zall).max() + pad, 24)
    field = InterpolatedField(bs, 4, rr, (0, 2 * np.pi / nfp, 48), zz, True, nfp=nfp, stellsym=True)
    # check the interpolation against the exact Biot-Savart field on the boundary
    s, _, _ = cc.surface(d)
    pts = np.ascontiguousarray(s.gamma().reshape(-1, 3)[::17])
    bs.set_points(pts)
    field.set_points(pts)
    interp_err = float(np.max(np.linalg.norm(field.B() - bs.B(), axis=1) / np.linalg.norm(bs.B(), axis=1)))

    # start points at phi = 0, where the cross-section is tall and thin: straight up from about the
    # magnetic axis (centre of the section on Z = 0) to 0.4 a past the top of the boundary
    R0s, Z0s = secs[0]
    on_mid = np.argsort(np.abs(Z0s))[:8]
    r_axis = 0.5 * (R0s[on_mid].min() + R0s[on_mid].max())
    z_top = float(np.interp(r_axis, *zip(*sorted(zip(R0s[Z0s > 0], Z0s[Z0s > 0])))))
    starts = np.linspace(0.05, z_top + 0.4, NLINES)
    # the tracer integrates dx/dt = B, so a toroidal transit takes 2 pi R / B_phi in "time"
    bs.set_points(np.array([[r_axis, 0.0, 0.0]]))
    tmax = 1.2 * TRANSITS * 2 * np.pi * r_axis / abs(bs.B()[0, 1])
    stop = [MinRStoppingCriterion(rr[0]), MaxRStoppingCriterion(rr[1]), MaxZStoppingCriterion(zz[1]),
            MinZStoppingCriterion(-zz[1])]  # leave the interpolation box -> lost
    # record each plane in every field period (equivalent by symmetry): plane index -> idx % 3
    planes = [p + 2 * np.pi * k / nfp for k in range(nfp) for p in phis]
    _, hits = compute_fieldlines(field, np.full(NLINES, r_axis), starts, tmax=tmax, tol=1e-9, phis=planes,
                                 stopping_criteria=stop)
    hits = [np.c_[h[:, 0], np.where(h[:, 1] >= 0, h[:, 1] % len(phis), h[:, 1]), h[:, 2:]] for h in hits]

    widths = [np.ptp(R) + 1.0 for R, _ in secs]  # equal-aspect panels sized to each section
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8), gridspec_kw={"width_ratios": widths})
    out = []
    for k, ax in enumerate(axs):
        for j, h in enumerate(hits):
            sel = h[h[:, 1] == k]
            if len(sel):
                R = np.hypot(sel[:, 2], sel[:, 3])
                ax.plot(R, sel[:, 4], ".", ms=0.6, color=plt.cm.viridis(j / NLINES))
        ax.plot(*secs[k], "r-", lw=1.2, label="target boundary")
        ax.set_aspect("equal")
        ax.set_title(f"phi = {phis[k] * nfp / np.pi:.1f} pi/nfp")
        ax.set_xlabel("R / a")
    axs[0].set_ylabel("Z / a")
    axs[0].legend(loc="upper right", fontsize=7)
    for j, h in enumerate(hits):  # transits completed before a line left the domain
        out.append(int(np.sum(h[:, 1] == 0)) // nfp if len(h) else 0)
    lost = [bool(n < TRANSITS * 0.95) for n in out]
    fig.suptitle(f"{i}: AR {d['aspect_ratio']:.1f}, {c['ncoils']} coils per half period, "
                 f"<|B.n|>/<|B|> = {c['bn_mean']:.1e}; {sum(lost)} of {NLINES} lines lost "
                 f"(starts Z = {starts[0]:.2f}-{starts[-1]:.2f} a at phi = 0, boundary top {z_top:.2f} a)", fontsize=10)
    fig.tight_layout()
    rc.RESULTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(rc.RESULTS / f"poincare_{i}.png", dpi=180)
    row = dict(id=i, aspect_ratio=d["aspect_ratio"], coils=stem.name, bn_mean=c["bn_mean"],
               interp_err=interp_err, start_R=float(r_axis), start_Z=starts.tolist(), boundary_Z=z_top,
               transits=out, lost=lost, seconds=round(time.perf_counter() - t0, 1))
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


if __name__ == "__main__":
    for i in sys.argv[1:]:
        r = run(i)
        inside = [z for z in r["start_Z"] if z <= r["boundary_Z"]]
        kept = [z for z, lost in zip(r["start_Z"], r["lost"]) if not lost and z <= r["boundary_Z"]]
        print(f"{i}: lines started inside the target boundary kept {len(kept)}/{len(inside)}; "
              f"outermost kept at Z = {max(kept, default=0):.2f} of {r['boundary_Z']:.2f} a; "
              f"interp err {r['interp_err']:.1e}; {r['seconds']} s", flush=True)
