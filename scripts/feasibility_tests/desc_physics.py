"""DESC physics checks for the viability pipeline (stage 3). Runs in the separate `desc` conda env.

Starts from the vacuum DESC equilibria desc_check.py saves (wout_<id>_M10.h5: fixed boundary,
M = N = L = 10, zero current) and, for each design:

  beta = 0   effective ripple eps_eff and Gamma_c (fast-particle confinement proxy), DESC's
             Mercier criterion
  beta = 2%  the same equilibrium re-solved with p = p0 (1 - rho^2) (that is, p ~ 1 - s, as in the
             VMEC++ beta scan), p0 set so the volume-averaged beta is 2%; then eps_eff, Mercier
             and ideal infinite-n ballooning (DESC's solver, cross-checked against COBRAVMEC by
             Gaur et al. 2025) on rho = 0.15-0.95, the window Gaur et al. use

Mercier and ballooning are judged on rho 0.15-0.95: at the axis dp/drho = 0 and at the edge the
equilibrium is least resolved.

    ~/miniforge3/envs/desc/bin/python scripts/feasibility_tests/desc_physics.py ID [ID ...]

Writes data/feasibility_tests/desc_physics_ledger.jsonl (one row per design and beta; resumable)
and the beta = 2% equilibria to data/feasibility_tests/desc/<id>_beta2.h5.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WOUTS = ROOT / "data" / "feasibility_tests" / "desc"
LEDGER = ROOT / "data" / "feasibility_tests" / "desc_physics_ledger.jsonl"
RHO_CONF = np.array([0.25, 0.5, 0.75])           # eps_eff and Gamma_c surfaces
RHO_STAB = np.linspace(0.15, 0.95, 9)            # Mercier and ballooning surfaces
BETA = 0.02
MU0 = 4e-7 * np.pi


def confinement(eq) -> dict:
    from desc.grid import LinearGrid
    from desc.objectives import EffectiveRipple, GammaC

    grid = LinearGrid(rho=RHO_CONF, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)
    out = {}
    for name, cls in (("eps_eff", EffectiveRipple), ("gamma_c", GammaC)):
        obj = cls(eq, grid=grid)
        obj.build(verbose=0)
        out[name] = np.asarray(obj.compute(eq.params_dict)).tolist()
    return out


def mercier(eq) -> dict:
    from desc.grid import LinearGrid

    grid = LinearGrid(rho=RHO_STAB, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    dm = grid.compress(eq.compute("D_Mercier", grid=grid)["D_Mercier"])
    return {"mercier": np.asarray(dm).tolist(), "mercier_unstable_fraction": float(np.mean(dm < 0))}


def ballooning(eq) -> dict:
    from desc.objectives import BallooningStability

    obj = BallooningStability(eq, rho=RHO_STAB, lambda0=0.0, w0=0.0, w1=1.0)  # max(lambda, 0) per surface
    obj.build(verbose=0)
    lam = np.asarray(obj.compute(eq.params_dict))
    return {"ballooning_max_lambda": lam.tolist(), "ballooning_stable": bool(np.all(lam <= 0))}


def beta_vol(eq) -> float:
    return float(eq.compute("<beta>_vol")["<beta>_vol"])


def finite_beta(eq0):
    """Re-solve eq0 (vacuum) with p = p0 (1 - rho^2) at <beta> = BETA (two solves: guess, rescale)."""
    from desc.profiles import PowerSeriesProfile

    eq = eq0.copy()
    B2 = float(eq0.compute("<|B|>_rms")["<|B|>_rms"]) ** 2
    p0 = BETA * B2 / MU0  # <p> = p0/2 for p ~ 1 - s, and beta = 2 mu0 <p> / <B^2>
    for _ in range(2):
        eq.pressure = PowerSeriesProfile(params=[p0, -p0], modes=[0, 2])
        eq.solve(verbose=0, ftol=1e-10, xtol=1e-12, gtol=1e-12, maxiter=500)
        p0 *= BETA / beta_vol(eq)
    return eq


def main() -> None:
    import desc.io

    done = set()
    if LEDGER.exists():
        done = {(r["id"], r["beta_target"]) for r in map(json.loads, LEDGER.read_text().splitlines())
                if r.get("ok")}
    for i in sys.argv[1:]:
        eq0 = None
        for bt in (0.0, BETA):
            if (i, bt) in done:
                continue
            t0 = time.perf_counter()
            row = {"id": i, "beta_target": bt}
            try:
                if eq0 is None:
                    eq0 = desc.io.load(str(WOUTS / f"wout_{i}_M10.h5"))
                if bt == 0.0:
                    eq = eq0
                    row.update(confinement(eq))
                else:
                    eq = finite_beta(eq0)
                    eq.save(str(WOUTS / f"{i}_beta2.h5"))
                    row.update(ballooning(eq))
                    row["eps_eff"] = confinement(eq)["eps_eff"]
                row.update(mercier(eq), beta=beta_vol(eq), ok=True)
            except Exception as e:  # noqa: BLE001
                row.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=4))
            row["seconds"] = round(time.perf_counter() - t0, 1)
            with LEDGER.open("a") as f:
                f.write(json.dumps(row) + "\n")
            msg = (f"beta {row['beta']:.4f} eps_eff {np.round(row.get('eps_eff', []), 4).tolist()} "
                   f"Mercier unstable {row['mercier_unstable_fraction']:.0%}"
                   + (f" ballooning stable {row['ballooning_stable']}" if bt else "")
                   if row["ok"] else row["error"][:150])
            print(f"{i} beta target {bt}: {msg} ({row['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
