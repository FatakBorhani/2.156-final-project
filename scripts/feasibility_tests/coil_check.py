"""Coil check (viability stage 4): can simple filament coils reproduce a Track A boundary?

Stage-2 coil optimization with SIMSOPT: stellarator-symmetric modular filament coils shaped so
their vacuum field is tangent to the plasma boundary. Every design is first scaled to minor
radius a = 1, the normalization the benchmark's L_gradB uses (and Kappel et al. 2024/2026), so
all lengths are in units of a. The protocol ("v2") follows published practice:

  - limits in units of a: coil-plasma distance d (0.75 a is reactor-like, e.g. Stellaris and
    Gil et al. 2025; 1.5 a is a harder test), coil-coil >= 0.4 a (Kappel et al. 2026),
    curvature <= 1.7/a, mean-squared curvature <= 0.5/a^2, coil length <= 2.5 x the length of
    a curve offset by d from the plasma cross-section (largest over the coil planes);
  - coils per half period scale with aspect ratio so neighbouring coils sit about 3 a apart
    along the torus (with a fixed number, widely spaced coils at large aspect ratio leave
    ripple between them);
  - Fourier order stepped 4 -> 8 -> 12, each step warm-started from the last (Giuliani et al.);
  - penalty weights raised x10 (up to twice) until every limit holds within 2%;
  - several starts per case (perturbed initial coils), keeping the best valid one (Wechsung et
    al. 2022 use 8).

Reported: <|B.n|>/<|B|> on the boundary (the literature's metric; about 1e-3 is good, <= 3e-3
acceptable at reactor scale: Stellaris' coils reach 2-4e-3) and the max of |B.n|/|B|.

    python scripts/feasibility_tests/coil_check.py --ids 0ba599fd66 --d 0.75,1.5 --starts 4
    python scripts/feasibility_tests/coil_check.py --report

Reads only our own Track A ledgers. Writes data/feasibility_tests/coil_ledger.jsonl (resumable;
rows from the first protocol have no "protocol" field), data/feasibility_tests/coils/ and
results/feasibility_tests/coil_check.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent import futures
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import resolution_check as rc  # noqa: E402

LEDGER = rc.DATA / "coil_ledger.jsonl"
COILS = rc.DATA / "coils"
PROTOCOL = "v2"

# limits, in units of the plasma minor radius a
CC_MIN = 0.4
KAPPA_MAX = 1.7
MSC_MAX = 0.5
LENGTH_FACTOR = 2.5             # coil length <= 2.5 x a curve offset by d from the cross-section
SPACING = 3.0                       # target toroidal coil spacing at the major radius
ORDERS = [(4, 500), (8, 1000), (12, 1500)]  # (Fourier order, L-BFGS-B iterations)
TOL = 0.02                          # a limit counts as met within 2%


def ncoils_for(aspect_ratio: float, nfp: int) -> int:
    """Coils per half period for about SPACING a between coils: spacing = pi A / (nfp n)."""
    return max(3, int(round(np.pi * aspect_ratio / (nfp * SPACING))))


def surface(design: dict):
    """The design's boundary as a SIMSOPT surface on a half-period grid, scaled to a = 1."""
    from constellaration.geometry import surface_rz_fourier as srf

    b = srf.SurfaceRZFourier.model_validate_json(design["boundary"])
    nfp = b.n_field_periods
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    phi = np.linspace(0, np.pi / nfp, 32, endpoint=False)
    tp = np.stack(np.meshgrid(theta, phi, indexing="ij"), axis=-1)
    s = srf.to_simsopt(b, theta_phi=tp)
    a = float(srf.evaluate_minor_radius(b))
    s.x = s.x / a
    return s, a, nfp


def _upgrade(curves, order):
    """Copy each curve's Fourier coefficients into a new curve of higher order."""
    from simsopt.geo import CurveXYZFourier

    out = []
    for c in curves:
        n = CurveXYZFourier(c.quadpoints, order)
        names = n.local_dof_names
        old = dict(zip(c.local_dof_names, c.x))
        n.x = np.array([old.get(k, 0.0) for k in names])
        out.append(n)
    return out


def optimize(design: dict, d: float, ncoils: int, start: int) -> dict:
    """One multi-stage coil optimization. Runs in a worker process."""
    from scipy.optimize import minimize
    from simsopt.field import BiotSavart, Current, coils_via_symmetries
    from simsopt.geo import (CurveCurveDistance, CurveLength, CurveSurfaceDistance, LpCurveCurvature,
                             MeanSquaredCurvature, create_equally_spaced_curves, curves_to_vtk)
    from simsopt.objectives import QuadraticPenalty, SquaredFlux

    row = {"id": design["id"], "d": d, "ncoils": ncoils, "start": start, "protocol": PROTOCOL}
    t0 = time.perf_counter()
    try:
        s, a, nfp = surface(design)
        R0 = float(s.get_rc(0, 0))
        rng = np.random.default_rng(1000 * start + 7)
        # Start each coil as a circle around the plasma's own cross-section at that coil's angle:
        # QI cross-sections are elongated and move up, down and sideways along the torus, so circles
        # centred on R = R0, Z = 0 would have to be huge to clear the plasma.
        curves = create_equally_spaced_curves(ncoils, nfp, stellsym=True, R0=R0, R1=1.0,
                                              order=ORDERS[0][0], numquadpoints=160)
        b = json.loads(design["boundary"])
        rcos, zsin = np.array(b["r_cos"]) / a, np.array(b["z_sin"]) / a
        mm = np.arange(rcos.shape[0])[:, None]
        nn = (np.arange(rcos.shape[1]) - (rcos.shape[1] - 1) // 2)[None, :]
        th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        perim = 0.0
        for i, c in enumerate(curves):
            phi = (i + 0.5) * np.pi / (nfp * ncoils)
            ang = mm[None] * th[:, None, None] - nn[None] * nfp * phi
            R = np.sum(rcos[None] * np.cos(ang), axis=(1, 2))
            Z = np.sum(zsin[None] * np.sin(ang), axis=(1, 2))
            Rc, Zc = 0.5 * (R.max() + R.min()), 0.5 * (Z.max() + Z.min())
            r1 = float(np.max(np.hypot(R - Rc, Z - Zc))) + d + 0.25
            perim = max(perim, float(np.sum(np.hypot(np.diff(R, append=R[0]), np.diff(Z, append=Z[0])))))
            c.set("xc(0)", np.cos(phi) * Rc)
            c.set("yc(0)", np.sin(phi) * Rc)
            c.set("zc(0)", Zc)
            c.set("xc(1)", np.cos(phi) * r1)
            c.set("yc(1)", np.sin(phi) * r1)
            c.set("zs(1)", -r1)
        # length cap: 2.5 x the length of a curve offset by d from the plasma cross-section (for a
        # circular cross-section of radius a this is 2.5 x 2 pi (1 + d)); our cross-sections are elongated
        lmax = LENGTH_FACTOR * (perim + 2 * np.pi * d)
        if start:  # perturbed starting coils
            for c in curves:
                c.x = c.x + rng.normal(0, 0.1, c.x.size) * (np.abs(c.x) > 0)
        currents = [Current(1.0) * 1e5 for _ in range(ncoils)]
        currents[0].fix_all()  # otherwise all currents -> 0 is a trivial solution
        weights = dict(cc=1e3, cs=1e3, k=1e1, msc=1e1, len=1e1)
        iterations = 0
        history = []
        for stage, (order, maxiter) in enumerate(ORDERS):
            if stage:
                curves = _upgrade(curves, order)
            for attempt in range(3):
                coils = coils_via_symmetries(curves, currents, nfp, True)
                allc = [c.curve for c in coils]
                bs = BiotSavart(coils)
                bs.set_points(s.gamma().reshape((-1, 3)))
                Jf = SquaredFlux(s, bs, definition="normalized")
                Jcc = CurveCurveDistance(allc, CC_MIN, num_basecurves=ncoils)
                Jcs = CurveSurfaceDistance(allc, s, d)
                Jk = [LpCurveCurvature(c, 2, KAPPA_MAX) for c in curves]
                Jmsc = [MeanSquaredCurvature(c) for c in curves]
                Jl = [CurveLength(c) for c in curves]
                JF = (Jf + weights["cc"] * Jcc + weights["cs"] * Jcs + weights["k"] * sum(Jk)
                      + weights["msc"] * sum(QuadraticPenalty(J, MSC_MAX, "max") for J in Jmsc)
                      + weights["len"] * sum(QuadraticPenalty(J, lmax, "max") for J in Jl))

                def fun(x):
                    JF.x = x
                    return JF.J(), JF.dJ()

                res = minimize(fun, JF.x, jac=True, method="L-BFGS-B", tol=1e-15,
                               options={"maxiter": maxiter, "maxcor": 300})
                JF.x = res.x
                iterations += int(res.nit)
                pts = s.gamma().reshape(-1, 3)
                g = dict(
                    min_coil_surface=float(min(np.min(np.linalg.norm(c.gamma()[:, None, :] - pts[None], axis=-1))
                                               for c in curves)),
                    min_coil_coil=float(Jcc.shortest_distance()),
                    max_curvature=float(max(np.max(c.kappa()) for c in curves)),
                    max_msc=float(max(J.J() for J in Jmsc)),
                    max_length=float(max(J.J() for J in Jl)))
                viol = dict(cs=g["min_coil_surface"] < d * (1 - TOL), cc=g["min_coil_coil"] < CC_MIN * (1 - TOL),
                            k=g["max_curvature"] > KAPPA_MAX * (1 + TOL), msc=g["max_msc"] > MSC_MAX * (1 + TOL),
                            len=g["max_length"] > lmax * (1 + TOL))
                history.append(dict(order=order, attempt=attempt, squared_flux=float(Jf.J()),
                                    violated=[k for k, v in viol.items() if v]))
                if not any(viol.values()) or stage < len(ORDERS) - 1:
                    break  # only escalate weights at the final order
                for k, v in viol.items():
                    if v:
                        weights[k] *= 10
        B = bs.B().reshape(s.gamma().shape)
        n = s.unitnormal()
        Bn = np.abs(np.sum(B * n, axis=-1))
        Bmag = np.linalg.norm(B, axis=-1)
        row.update(ok=True, valid=not any(viol.values()), violated=[k for k, v in viol.items() if v],
                   iterations=iterations, minor_radius=a, aspect_ratio=R0, length_limit=lmax,
                   bn_mean=float(Bn.mean() / Bmag.mean()), bn_max=float((Bn / Bmag).max()),
                   squared_flux=float(Jf.J()), history=history, **g)
        COILS.mkdir(parents=True, exist_ok=True)
        stem = COILS / f"{design['id']}_d{d:g}_n{ncoils}_s{start}_{PROTOCOL}"
        bs.save(str(stem) + ".json")
        curves_to_vtk(allc, str(stem))
    except Exception as e:  # noqa: BLE001
        row.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=4))
    row["seconds"] = round(time.perf_counter() - t0, 1)
    return row


def run(ds: list[dict], dists: list[float], starts: int, workers: int) -> None:
    done = {(r["id"], r["d"], r.get("start")) for r in rc.read(LEDGER)
            if r.get("ok") and r.get("protocol") == PROTOCOL}
    todo = [(x, d, ncoils_for(x["aspect_ratio"], 3), k) for x in ds for d in dists for k in range(starts)
            if (x["id"], d, k) not in done]
    print(f"{len(todo)} coil optimizations with {workers} workers", flush=True)
    if not todo:
        return
    with futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver")) as ex, \
            LEDGER.open("a") as f:
        jobs = {ex.submit(optimize, *t): t for t in todo}
        for job in futures.as_completed(jobs):
            x, d, n, k = jobs[job]
            r = job.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            msg = (f"<|B.n|>/<|B|> {r['bn_mean']:.2e} (max {r['bn_max']:.2e}), "
                   f"{'valid' if r['valid'] else 'INVALID ' + ','.join(r['violated'])}, coil-plasma "
                   f"{r['min_coil_surface']:.2f}, coil-coil {r['min_coil_coil']:.2f}, curvature "
                   f"{r['max_curvature']:.2f}, {r['iterations']} it" if r["ok"] else r["error"][:150])
            print(f"{x['id']} AR {x['aspect_ratio']:.1f} d {d:g} ncoils {n} start {k}: {msg} ({r['seconds']:.0f} s)",
                  flush=True)


def report() -> None:
    best = {}
    for r in rc.read(LEDGER):
        if r.get("ok") and r.get("protocol") == PROTOCOL:
            k = (r["id"], r["d"])
            key = (not r["valid"], r["bn_mean"])
            if k not in best or key < (not best[k]["valid"], best[k]["bn_mean"]):
                best[k] = r
    out = {}
    for (i, d), r in sorted(best.items(), key=lambda kv: (kv[1]["aspect_ratio"], kv[0][1])):
        out.setdefault(i, {"aspect_ratio": r["aspect_ratio"], "ncoils": r["ncoils"]})[f"d{d:g}"] = {
            k: r[k] for k in ("bn_mean", "bn_max", "valid", "violated", "min_coil_surface", "min_coil_coil",
                              "max_curvature", "max_msc", "max_length", "start")}
        print(f"{i} AR {r['aspect_ratio']:.1f} d {d:g} n {r['ncoils']}: {r['bn_mean']:.1e} "
              f"{'valid' if r['valid'] else 'INVALID'}")
    rc.RESULTS.mkdir(parents=True, exist_ok=True)
    (rc.RESULTS / "coil_check.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default="")
    p.add_argument("--d", default="0.75,1.5", help="coil-plasma distances, in minor radii")
    p.add_argument("--starts", type=int, default=4, help="starting coil sets per case")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not a.report:
        ids = set(a.ids.split(","))
        sel = [x for x in rc.designs() if x["id"] in ids]
        if ids - {x["id"] for x in sel}:
            sys.exit(f"unknown ids: {ids - {x['id'] for x in sel}}")
        from evaluate import default_workers
        run(sel, [float(x) for x in a.d.split(",")], a.starts, a.workers or default_workers())
    report()


if __name__ == "__main__":
    main()
