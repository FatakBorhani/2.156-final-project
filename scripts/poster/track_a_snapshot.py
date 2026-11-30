"""Snapshot Track A's feasible designs from a git ref (default HEAD), without checking it out.

Pass --ref origin/main to show Leif's newest front before this branch merges it. Reads every
results/feasibility_tests/*feasible_designs.jsonl at the ref plus raise.json's front (Test 12's
4 cVAE designs were never exported to a jsonl), de-duplicates on (A, L_gradB), checks the total
against the ref's latest combined-hypervolume file, and writes results/poster/track_a_designs.json,
which poster_numbers.py uses when present.

    python scripts/poster/track_a_snapshot.py [--ref origin/main]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "seeded")]
from loop import hypervolume  # noqa: E402

DIR = "results/feasibility_tests/"


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ref = ap.parse_args().ref
    files = [f for f in git("ls-tree", "-r", "--name-only", ref, DIR).split() if f.endswith("feasible_designs.jsonl")]
    seen = {}
    for f in sorted(files):
        for line in git("show", f"{ref}:{f}").splitlines():
            if line.strip():
                r = json.loads(line)
                seen.setdefault((round(r["aspect_ratio"], 6), round(r["L_gradB"], 6)),
                                [r["aspect_ratio"], r["L_gradB"], Path(f).stem])
    for r in json.loads(git("show", f"{ref}:{DIR}raise.json"))["front"]:
        seen.setdefault((round(r["aspect_ratio"], 6), round(r["L_gradB"], 6)),
                        [r["aspect_ratio"], r["L_gradB"], "raise.json front"])
    pts = list(seen.values())
    A, L = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    hv = hypervolume(A, L)
    # the latest combined file at the ref states Leif's own total; ours must match it
    combined = [f for f in git("ls-tree", "--name-only", ref, DIR).split() if f.endswith("_combined.json")]
    checks = {}
    for f in combined:
        c = json.loads(git("show", f"{ref}:{f}"))
        checks[Path(f).name] = c.get("hypervolume_with_A_and_B")
    best = max(v for v in checks.values() if v is not None) if checks else None
    if best is not None:
        assert abs(hv - best) < 1e-6, f"snapshot HV {hv} != latest combined {best}"
    out = {"ref": ref, "commit": git("rev-parse", ref).strip(), "designs": len(pts), "hv": hv,
           "checked_against": checks, "points": pts}
    (ROOT / "results/poster").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/poster/track_a_designs.json").write_text(json.dumps(out))
    print(f"Track A at {ref} ({out['commit'][:7]}): {len(pts)} designs, HV {hv:.3f} (matches {best})")


if __name__ == "__main__":
    main()
