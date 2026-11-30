#!/bin/bash
# Rebuild every poster/report figure: Track A's snapshot, then the numbers, then each figure.
# Outputs go to results/poster/ (PDF for the poster and report, 300-dpi PNG for slides).
# Needs the project's data/ (gitignored: the simulation ledgers and training table), so it runs
# only where the simulations were run; numbers.json and the figures themselves are committed.
# Stops at the first failing step.
#   bash scripts/poster/make_all.sh          (PY=/path/to/python to use another interpreter)
cd "$(dirname "$0")" || exit 1
PY=${PY:-$HOME/miniforge3/envs/stellarator/bin/python}
export MPLBACKEND=Agg OMP_NUM_THREADS=1
set -eo pipefail
quiet() { sed -E '/RuntimeWarning|nanmax|dict\(ds|dict\(ours|NOT subset/d'; }
$PY track_a_snapshot.py
$PY poster_numbers.py 2>&1 | quiet
for f in fig_hypervolume fig_hv_combined fig_generators fig_screen fig_shapes fig_novelty fig_pipeline table_methods; do
  $PY "$f.py" 2>&1 | quiet
done
